#!/usr/bin/env python3
"""T79 M-extension Fiat-Shamir ledger: Magnetar (RV64IM) frontend + the unchanged akita-B PCS.

Final for the shipped configuration: the M-extension spec (specs/binary-jolt/rv64m.md, variant A: 416-bit
M rows, the CPU adder reused, IntMul) with the ROM specialization of M15, and routing redesign R1: coverage (M8) folded into the M Router (its gamma takes Spartan's mcov claim; coverage's l rounds
and A* go), Trees M with one tree whose first gamma follows kappa_4^R (3 bits); and R6:
the M Router's j phase (l rounds of loss 2, and A) is folded into Trees M's root layer, which runs with the
Router's row weight E (M7, M10); and R3: the Router's t phase runs inside DL-B's
sumcheck (one gamma site, the n rounds joint, DL-B's kappa_7, kappa_6 and a new kappa_4), the Router and Trees M
move after DL-A, the register Twist takes the Router's wv at DL-B's point (7 claims, 3 value points) and Mosaic
one Inc_reg claim fewer (88 + n).

Every frontend challenge site is enumerated in transcript order (rv64m.md M11, M13, M15; README 5.9
for the base stages), with an explicit `fresh` flag: True iff a prover message or a grinding nonce is
absorbed between the previous challenge and this one. A squeeze run is a maximal sequence of sites whose
later members are not fresh; its gate is the grinding of its first site, and its rate is
L_run / 2^(128 + gate). Every run must have rate <= 2^-128.

ROM specialization (M15). The image's operation set P (the OR of `mop` over the 2^14 ROM rows) is public.
- P != 0: the M circuit C_M(n, P) is the full one with k_o := 0 for o not in P. In the definitions of M5
  (normalized guard lists) a case whose guard loses all its k columns is deleted; R2_M/R128_M keep their
  rows. The source sets S of DL-M1 and DL-M2, their kappa sites and their output claims are derived from
  the remaining cases by the rule of README 5.10.2 step 3 (blocks, committed blocks whole); this module
  transcribes M5 at block level (M5_TERMS) and derives them.
- P = 0 (RV64I image): no M table, no M stage (ell := 0); the CPU stages of the M extension only.

Self-checks (all asserted):
- M off: the base ledger (ledger.json) exactly: sigma_L = 103n + 418, 34n + 162 sites with b >= 1, the same
  grinding work and site count, exactly 16 multi-site runs.
- Full set, 17 <= n <= 32 (Trees M has D = 32) and 1 <= l <= n-1: sigma_L = 103n + 66l + 676 + 2[l >= n-4],
  28 multi-site runs. 9 <= n <= 16 (D = 16): 27 runs; the closed form does not apply there.
- Every nonempty P (all 8191, grouped by the blocks their S sets contain): sigma_L = full - 4 [P has no
  division], 28 runs for n >= 17; every run and site at rate <= 2^-128 for n = 17..24 and every l = 1..n-1.
- P = 0: sigma_L = 103n + 422, 16 multi-site runs, n_G = n + 8.
- Layout: the placement rule of M12 (sort by size, PI last, each at the next multiple of its size) gives
  n_G = n + 8 + [l >= n-4] (n >= 17), |G|_used = 236 2^n + 416 2^l + 1024 for l >= 5 and the gaps 192, 384,
  768, 512 bits before PI for l = 1..4; the CPU bases are the base protocol's iff l <= n - 6.

The IntMul sites are a transcription of crates/binary-jolt/src/intmul/ledger.rs (`sites(l, parity=true)`,
Track A @ 72d58130), whose census test checks them against the implemented verifier.

Output: ledger-rv64m.json (its TeX tables are no longer part of the report). Also asserts that fiat-shamir.md and
rv64m.md quote the closed forms, run counts and n = 12 totals.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys

K_LOG2 = 128
TARGET = 128
L_RAM = 20
L_MIN = 8                 # implementation floor of l (mtable::L_MIN); the analysis covers l >= 1
M_ROW_BITS = 416          # committed bits per M-table row (M4); the frontend of specs/binary-jolt/jolt/ commits R and
                          # C1..C4 on a 2^l_g-row prefix instead (J10.2, ledger_jolt.layout)
CPU_BITS = 236            # committed bits per cycle (R 4.1)
PI_BITS = 1024

# Committed components (R 4.1 order, then M12 order) as (name, bits per cycle/row).
CPU_COMPONENTS = (("D.rest0", 64), ("Inc_reg", 64), ("Inc_ram", 64), ("D.pc", 16), ("D.rest1", 16),
                  ("D.cause", 4), ("D.rest2", 4), ("D.rest3", 2), ("D.halt", 1), ("D.rest4", 1))
M_COMPONENTS = (("M.Q", 64), ("M.R", 64), ("M.C1", 64), ("M.C2", 64), ("M.C3", 64), ("M.C4", 64), ("M.T", 32))
assert sum(b for _, b in CPU_COMPONENTS) == CPU_BITS and sum(b for _, b in M_COMPONENTS) == M_ROW_BITS

# ---------------------------------------------------------------------------------------------------
# M operations (M2 `mop` bit order) and the M5 definitions at block level.
OPS = ("MUL", "MULH", "MULHSU", "MULHU", "MULW", "DIV", "DIVU", "REM", "REMU", "DIVW", "DIVUW", "REMW", "REMUW")
FULL = (1 << 13) - 1


def ops(*names):
    return frozenset(OPS.index(x) for x in names)


MULS = ops("MUL", "MULH", "MULHSU", "MULHU", "MULW")          # mul
MUL64 = ops("MUL", "MULH", "MULHSU", "MULHU")                 # mul64
MH = ops("MULH", "MULHSU", "MULHU")                           # mh
MHS = ops("MULH", "MULHSU")                                   # mhs
D64 = ops("DIV", "DIVU", "REM", "REMU")                       # d64
DW = ops("DIVW", "DIVUW", "REMW", "REMUW")                    # dW
DV = D64 | DW                                                 # dv
SD64 = ops("DIV", "REM")                                      # sd64
SDW = ops("DIVW", "REMW")                                     # sdW
SD = SD64 | SDW                                               # sd
NW = MUL64 | D64                                              # nW
K0, K1, K4 = ops("MUL"), ops("MULH"), ops("MULW")

# z_M blocks (M4): name -> (base, log2 width, kind). kind: router / committed / dl-m2 / dl-m1 / const.
BLOCKS = {
    "x": (0, 6, "router"), "y": (64, 6, "router"), "w": (128, 6, "router"), "cc": (192, 6, "router"),
    "Q": (256, 6, "committed"), "R": (320, 6, "committed"), "C1": (384, 6, "committed"),
    "C2": (448, 6, "committed"), "C3": (512, 6, "committed"), "C4": (576, 6, "committed"),
    "a": (640, 6, "dl-m2"), "b": (704, 6, "dl-m2"), "lo": (768, 6, "dl-m2"), "E": (832, 6, "dl-m2"),
    "p": (896, 6, "dl-m1"), "pp": (960, 6, "dl-m1"), "hi": (1024, 6, "dl-m1"), "yn": (1088, 6, "dl-m1"),
    "T": (1152, 5, "committed"), "k": (1184, 4, "router"), "sg": (1200, 3, "dl-m2"),
}

# M5 in normalized broadcast form, one entry per (block, case): (layer, block, guard, source blocks).
# guard: a frozenset of operations (the guard is the sum of their k columns: block k), "sg" (an sg
# column or a sum of sg columns), or "const". The source blocks are the blocks read by the case's
# sources over all columns f (c1_f, c2_f, c3_f are columns of C1, C2, C3; carry_f of cc; z_R of C1;
# ov of C2), i.e. what README 5.10.2 step 3 puts into S.
M5_TERMS = (
    # DL-M2
    ("DL-M2", "a", DV, {"Q"}), ("DL-M2", "a", MULS, {"x"}), ("DL-M2", "a", MUL64, {"x"}),
    ("DL-M2", "b", MULS | DV, {"y"}), ("DL-M2", "b", NW, {"y"}), ("DL-M2", "b", SDW, {"y"}),
    ("DL-M2", "lo", K0, {"w"}), ("DL-M2", "lo", K4, {"w", "Q"}), ("DL-M2", "lo", MH, {"Q"}),
    ("DL-M2", "lo", DV, {"x", "R", "C3"}), ("DL-M2", "lo", D64, {"x"}), ("DL-M2", "lo", SDW, {"x"}),
    ("DL-M2", "E", MH, {"w"}), ("DL-M2", "E", K0, {"Q"}), ("DL-M2", "E", SD64, {"x"}),
    ("DL-M2", "E", SDW, {"x"}), ("DL-M2", "E", SD, {"R", "C2", "C3"}),
    ("DL-M2", "sg", MHS, {"x"}), ("DL-M2", "sg", SD, {"Q"}), ("DL-M2", "sg", K1 | SD64, {"y"}),
    ("DL-M2", "sg", SDW, {"y", "x"}), ("DL-M2", "sg", SD64, {"x"}), ("DL-M2", "sg", D64, {"cc"}),
    ("DL-M2", "sg", DW, {"cc"}),
    # DL-M1
    ("DL-M1", "p", "sg", {"b"}), ("DL-M1", "pp", "sg", {"a"}),
    ("DL-M1", "hi", "sg", {"b"}), ("DL-M1", "hi", "sg", {"a"}), ("DL-M1", "hi", "const", {"E", "C1", "C2"}),
    ("DL-M1", "yn", D64, {"y", "cc"}), ("DL-M1", "yn", DW, {"y", "cc"}), ("DL-M1", "yn", "sg", {"cc"}),
    ("DL-M1", "yn", "sg", {"cc"}),
)


def layer_sources(layer, P):
    """The block-level source set S of a DL-M layer in C_M(n, P) (M15, README 5.10.2 step 3)."""
    S = set()
    for ly, _blk, guard, src in M5_TERMS:
        if ly != layer:
            continue
        if isinstance(guard, frozenset):
            if not any(P >> o & 1 for o in guard):
                continue              # every k column of the guard is 0: the case is deleted
            S.add("k")
        elif guard == "sg":
            S.add("sg")
        S |= src
    return S


def kappa_widths(S):
    """Distinct widths of the source blocks, ordered by the first block of each width in ascending z."""
    widths = []
    for name in sorted(S, key=lambda b: BLOCKS[b][0]):
        lw = BLOCKS[name][1]
        if lw not in widths:
            widths.append(lw)
    return widths


def opset_signature(P):
    """Everything of C_M(n, P) that the transcript shape depends on."""
    return (tuple(sorted(layer_sources("DL-M1", P))), tuple(sorted(layer_sources("DL-M2", P))))


def has(P, group):
    return any(P >> o & 1 for o in group)


# ---------------------------------------------------------------------------------------------------
def ceil_log2(x):
    return 0 if x <= 1 else (x - 1).bit_length()


class Ledger:
    def __init__(self):
        self.sites = []

    def add(self, stage, role, loss, m=1, rounds=1, degree=None, b=None, fresh=True, note=""):
        """rounds > 1: that many sumcheck rounds, each its own site and each fresh (it follows its message)."""
        if b is None:
            b = ceil_log2(loss)
        self.sites.append(dict(stage=stage, role=role, loss=loss, elements=m, multiplicity=rounds,
                               degree=degree, grind_bits=b, fresh=fresh if rounds == 1 else True,
                               rate_log2=math.log2(loss) - K_LOG2 - b, note=note))

    def expanded(self):
        for s in self.sites:
            for _ in range(s["multiplicity"]):
                yield s


def kappa_sites(lg, stage, widths, labels=None):
    """The kappa sites of a definition layer (README 5.10.2 step 5 as amended by rv64m.md M10 item 3): every
    kappa_lw grinds ceil(log2 lw) bits except the last, which grinds ceil(log2(lw + 1)): its squeeze run
    also holds the next stage's batching gamma (loss 1)."""
    for i, lw in enumerate(widths):
        last = i == len(widths) - 1
        label = f"kappa_{lw}" + (f" ({labels[i]})" if labels else "") + \
            (f" (last; run with the next gamma: {lw + 1})" if last else "")
        lg.add(stage, label, lw, m=lw, b=ceil_log2(lw + 1) if last else ceil_log2(lw))


def tree_group(lg, stage, D, trees, row_vars, first_fresh=True):
    d = int(math.log2(D))
    for l in range(d, 0, -1):
        lg.add(stage, f"product-tree D={D} layer {l} batching gamma", 1, m=trees, b=0,
               fresh=(l == d and first_fresh), note="one site per layer per group; joins sigma_(l+1)'s run for l < d")
        lg.add(stage, f"product-tree D={D} layer {l} rounds", 3, rounds=(d - l) + row_vars, degree=3)
        lg.add(stage, f"product-tree D={D} layer {l} sigma", 1, m=trees, b=1)


def merge(lg, stage, what, claims, row_vars):
    lg.add(stage, f"tree-merge {what} gamma_1..gamma_{claims - 1}", 1, m=claims - 1, b=0)
    lg.add(stage, f"tree-merge {what} rounds", 2, rounds=row_vars, degree=2)


def intmul_sites(lg, l):
    """crates/binary-jolt/src/intmul/ledger.rs sites(l, true), in transcript order."""
    st = "IntMul"
    lg.add(st, "r0 (row point)", l, m=l, b=ceil_log2(l), note="l-variate multilinear test")
    for j in range(6, 0, -1):
        lg.add(st, f"p1 layer {j} rounds", 3, rounds=(6 - j) + l, degree=3, b=2)
        if j >= 2:
            lg.add(st, f"p1 sigma {j}", 1, b=0)
    lg.add(st, "p2 beta (64 twisted leaves + y0)", 1, m=65, b=0)
    lg.add(st, "p2 rounds (challenges reused as the parity point)", 4, rounds=l, degree=3, b=2,
           note="loss 3 + 1 (union bound with the parity zerocheck; the intersection bound is 3)")
    for j in range(6, 1, -1):
        lg.add(st, f"p3 gamma {j} (3 trees)", 1, m=3, b=0, fresh=(j == 6))
        lg.add(st, f"p3 layer {j} rounds", 3, rounds=(6 - j) + l, degree=3, b=2)
        lg.add(st, f"p3 sigma {j} (shared by 3 trees)", 1, b=1)
    lg.add(st, "p4 gamma, lambda_0..63, mu", 1, m=68, b=0, fresh=False)
    lg.add(st, "p4 rounds", 3, rounds=5 + l, degree=3, b=2)


def m_claims(P):
    """Claim counts of the M stages for C_M(n, P), P != 0 (M10, M11, M15)."""
    S1, S2 = layer_sources("DL-M1", P), layer_sources("DL-M2", P)
    dl_m1 = 4 + 1                                                     # Z_b p, pp, hi, yn; IntMul hi
    dl_m2 = 5 + 3 + len(S1 & {"a", "b", "E", "sg"})                   # Z_b; IntMul a, b, lo; DL-M1
    router = 5 + len(S1 & {"y", "cc", "k"}) + len(S2 & {"x", "y", "w", "cc", "k"})
    mosaic_m = 7 + len(S1 & {"C1", "C2"}) + len(S2 & {"Q", "R", "C2", "C3"}) + 1   # + D.rest0
    return dict(S1=S1, S2=S2, dl_m1=dl_m1, dl_m2=dl_m2, router=router, mosaic_m=mosaic_m)


def frontend_sites(n, l=None, l_ram=L_RAM, P=FULL):
    """l = None: the base frontend (self-check). Otherwise the M extension for an image with operation set P: P != 0
    with an M table of 2^l rows (1 <= l <= n), or P = 0 (RV64I image, l = 0: no M stage)."""
    rv64m = l is not None
    M = rv64m and P != 0
    assert not rv64m or (l == 0) == (P == 0), (l, P)
    mc = m_claims(P) if M else None
    lg = Ledger()
    # 5.1 CPU Spartan (unchanged)
    lg.add("5.1 Spartan", "tau = (tau_u, tau_2, tau_128)", n + 12, m=n + 12)
    lg.add("5.1 Spartan", "F128 row-phase rounds", 3, rounds=5, degree=3)
    lg.add("5.1 Spartan", "lambda", 1, b=0, fresh=False)
    lg.add("5.1 Spartan", "joint cycle-phase rounds", 3, rounds=n, degree=3)
    lg.add("5.1 Spartan", "F2 row-phase rounds", 3, rounds=7, degree=3)
    lg.add("5.1 Spartan", "rho (6)", 1, m=6, b=0)
    lg.add("5.1 Spartan", "inner rounds", 2, rounds=10, degree=2)
    # 5.2 Next and boundary
    lg.add("5.2 Next", "mu (3)", 1, m=3, b=0)
    lg.add("5.2 Next", "rounds", 2, rounds=n, degree=2)
    lg.add("5.2 Next", "boundary bit points", 4, m=6)
    # 5.3, 5.4 Routers
    lg.add("5.3 shift Router", "h, s, i rounds", 2, rounds=15, degree=2)
    lg.add("5.3 shift Router", "t rounds", 4, rounds=n, degree=4)
    lg.add("5.4 load Router", "h, x, a' rounds", 2, rounds=12, degree=2)
    lg.add("5.4 load Router", "t rounds", 4, rounds=n, degree=4)
    if M:
        # 5a M-Spartan (M6): R2_M and R128_M keep their rows under every P (M15)
        st = "M-Spartan"
        lg.add(st, "tau_M = (tau_j, tau_2, tau_128)", l + 12, m=l + 12)
        lg.add(st, "K-row phase rounds", 3, rounds=4, degree=3)
        lg.add(st, "lambda_M", 1, b=0, fresh=False)
        lg.add(st, "joint row-phase rounds", 3, rounds=l, degree=3)
        lg.add(st, "F2 row-phase rounds", 3, rounds=8, degree=3)
        lg.add(st, "rho_M (6)", 1, m=6, b=0)
        lg.add(st, "inner rounds", 2, rounds=11, degree=2)
        # 5b IntMul and kappa_I (M9)
        intmul_sites(lg, l)
        lg.add("IntMul output", "kappa_I (4 words share it)", 6, m=6, b=3,
               note="intersection over the four words; its run with DL-M1 gamma has loss 7")
        # 5c DL-M1, 5d DL-M2 (M10, M15): S and the kappa sites follow from C_M(n, P)
        lg.add("DL-M1", f"gamma ({mc['dl_m1']} claims)", 1, m=mc["dl_m1"], b=0, fresh=False)
        lg.add("DL-M1", "rounds", 3, rounds=l, degree=3)
        kappa_sites(lg, "DL-M1", kappa_widths(mc["S1"]))
        lg.add("DL-M2", f"gamma ({mc['dl_m2']} claims)", 1, m=mc["dl_m2"], b=0, fresh=False)
        lg.add("DL-M2", "rounds", 3, rounds=l, degree=3)
        kappa_sites(lg, "DL-M2", kappa_widths(mc["S2"]))
        # 5e M Router and 5g Trees M run with DL-B since R3 (below); DL-M2's last kappa is followed by
        # the store's fresh point, which grinds (fresh)
    # 5.5 fresh point and store Router
    lg.add("5.5 store", "fresh increment point (nu_t, nu_o)", n + 6, m=n + 6)
    lg.add("5.5 store Router", "h, x, a' rounds", 2, rounds=12, degree=2)
    lg.add("5.5 store Router", "t rounds", 5, rounds=n, degree=5)
    # 5.7 RAM Twist
    lg.add("5.7 RAM Twist", "read batching gamma", 1, m=2, b=0)
    lg.add("5.7 RAM Twist", "cycle rounds", 3, rounds=n, degree=3)
    lg.add("5.7 RAM Twist", "address rounds", 2, rounds=l_ram, degree=2)
    lg.add("5.7 RAM Twist", "Val-evaluation beta", 1, m=2, b=0)
    lg.add("5.7 RAM Twist", "Val-evaluation rounds", 3, rounds=n, degree=3)
    # Trees A
    merge(lg, "Trees A", "RAM RA (2 claims)", 2, n)
    tree_group(lg, "Trees A", 4, 2, n)
    tree_group(lg, "Trees A", 8, 1, n)
    tree_group(lg, "Trees A", 2 ** ceil_log2(l_ram), 1, n)
    # DL-A
    lg.add("DL-A bitwise", "bit and cycle rounds", 3, rounds=6 + n, degree=3)
    lg.add("DL-A broadcast", "gamma (21 claims)", 1, m=1 + l_ram, b=0)
    lg.add("DL-A broadcast", "rounds", 3, rounds=n, degree=3)
    kappa_sites(lg, "DL-A broadcast", [7, 6])
    # DL-B
    if M:
        # R3: DL-B with the M Router (M7; coverage M8 folded in, R1) in one sumcheck: one gamma (DL-B's 13
        # claims, then the Router's routed claims and mcov), n joint rounds of degree 3, then DL-B's
        # kappa_7, kappa_6 and kappa_4 (rom3, the Router's; last, its run holds Trees M's first gamma)
        lg.add("DL-B + M Router", f"gamma (13 + {mc['router']} claims + mcov)", 1, m=13 + mc["router"] + 1, b=0,
               fresh=False)
        lg.add("DL-B + M Router", "joint rounds", 3, rounds=n, degree=3)
        kappa_sites(lg, "DL-B + M Router", [7, 6, 4])
        # 5g Trees M (M10): one tree (the Router's weighted address claim, R6) whose root layer carries the
        # Router's row weight; no message after kappa_4
        tree_group(lg, "Trees M", 2 ** ceil_log2(n), 1, l, first_fresh=False)
    else:
        lg.add("DL-B broadcast", "gamma (13 claims)", 1, m=13, b=0, fresh=False)
        lg.add("DL-B broadcast", "rounds", 3, rounds=n, degree=3)
        kappa_sites(lg, "DL-B broadcast", [7, 6])
    # register Twist: the M Router adds wv at DL-B's (kappa_6, r'_B) (R3: its rv1, rv2 are DL-B's own
    # claims), a second write point at an existing value point; Trees M's leaf values precede gamma
    lg.add("5.6 register Twist", "read/write batching gamma", 1, m=7 if M else 6, b=0, fresh=M)
    lg.add("5.6 register Twist", "cycle rounds", 3, rounds=n, degree=3)
    lg.add("5.6 register Twist", "address rounds", 2, rounds=5, degree=2)
    lg.add("5.6 register Twist", "Val-evaluation beta", 1, m=3, b=0)
    lg.add("5.6 register Twist", "Val-evaluation rounds", 3, rounds=n, degree=3)
    # Trees B
    merge(lg, "Trees B", "WA (2 claims)", 2, n)
    tree_group(lg, "Trees B", 8, 3, n)
    # DL-C: the M extension adds rom3 (kappa_4) for every image, RV64I included (the CPU circuit is the same)
    lg.add("DL-C broadcast", "gamma (20 claims)", 1, m=20, b=0)
    lg.add("DL-C broadcast", "rounds", 3, rounds=n, degree=3)
    kappa_sites(lg, "DL-C broadcast", [7, 4] if rv64m else [7], ["rom0", "rom3"] if rv64m else ["rom0"])
    # Shout and its tree: the base protocol 9 claims; the M extension adds rom3 from Spartan and DL-C, and from the M Router if P != 0
    lg.add("5.8 Shout", "gamma", 1, m=(12 if M else 11) if rv64m else 9, b=0, fresh=False)
    lg.add("5.8 Shout", "address rounds", 2, rounds=14, degree=2)
    lg.add("5.8 Shout", "cycle rounds", 2, rounds=n, degree=2)
    tree_group(lg, "Shout tree", 16, 1, n)
    # Mosaic
    n_g = layout(n, l)["n_G"] if M else n + 8
    lg.add("7.2 Mosaic", "alpha", 1, m=(73 + 1 + mc["mosaic_m"] + n) if M else 73, b=0)
    lg.add("7.2 Mosaic", "rounds (7 low + n_G - 7 high)", 2, rounds=n_g, degree=2)
    return lg


def layout(n, l):
    """The placement rule of M12 (R 4.2 amended): every component but PI sorted by size, descending, ties
    by table order (CPU before M); PI last; each placed at the next multiple of its size. l = 0: no M
    components."""
    comps = [(name, bits << n, 0, i) for i, (name, bits) in enumerate(CPU_COMPONENTS)]
    if l:
        comps += [(name, bits << l, 1, i) for i, (name, bits) in enumerate(M_COMPONENTS)]
    comps.sort(key=lambda c: (-c[1], c[2], c[3]))
    base, bases = 0, {}
    for name, size, _, _ in comps + [("PI", PI_BITS, 2, 0)]:
        base = -(-base // size) * size
        bases[name] = base
        base += size
    used = base
    n_g = ceil_log2(used)
    cpu_base = {name: b for name, b in zip([c[0] for c in CPU_COMPONENTS],
                                          [0, 64, 128, 192, 208, 224, 228, 232, 234, 235])}
    return dict(used_bits=used, n_G=n_g, log_carriers=n_g - 7, crosses=(n_g > n + 8),
                gap_before_PI=bases["PI"] - (CPU_BITS * 2 ** n + (M_ROW_BITS * 2 ** l if l else 0)),
                cpu_bases_unchanged=all(bases[k] == v << n for k, v in cpu_base.items()))


def runs(lg):
    out = []
    for s in lg.expanded():
        if out and not s["fresh"]:
            out[-1]["sites"].append(f'{s["stage"]}: {s["role"]}')
            out[-1]["loss"] += s["loss"]
        else:
            out.append(dict(sites=[f'{s["stage"]}: {s["role"]}'], loss=s["loss"], gate=s["grind_bits"]))
    for r in out:
        r["rate_log2"] = math.log2(r["loss"]) - K_LOG2 - r["gate"]
    return out


def summary(lg):
    ex = list(lg.expanded())
    rs = runs(lg)
    multi = [r for r in rs if len(r["sites"]) > 1]
    sigma = sum(s["loss"] for s in ex)
    return dict(site_count=len(ex), sigma_L=sigma, interactive_error_log2=math.log2(sigma) - K_LOG2,
                sites_with_grinding=sum(1 for s in ex if s["grind_bits"] >= 1),
                grinding_work_sum_2b=sum(2 ** s["grind_bits"] for s in ex if s["grind_bits"] >= 1),
                challenge_elements=sum(s["elements"] for s in ex),
                non_fresh_sites=sum(1 for s in ex if not s["fresh"]),
                multi_site_runs=len(multi), max_run_rate_log2=max(r["rate_log2"] for r in rs),
                min_margin_bits=-TARGET - max(r["rate_log2"] for r in rs),
                multi_site_squeeze_runs=[dict(sites=r["sites"], loss=r["loss"], gate_bits=r["gate"],
                                              rate_log2=r["rate_log2"]) for r in multi])


def closed_form(n, l, P=FULL):
    """sigma_L closed forms, valid for 17 <= n <= 32 (Trees M has D = 32)."""
    if P == 0:
        return 103 * n + 422
    return 103 * n + 66 * l + 676 + 2 * (l >= n - 4) - 4 * (not has(P, DV))


HERE = os.path.dirname(os.path.abspath(__file__))


def check_base():
    base_ledger = json.load(open(os.path.join(HERE, "ledger.json")))
    for n in range(17, 25):
        s = summary(frontend_sites(n))
        ref = base_ledger["frontend"][str(n)]["summary"]
        assert s["sigma_L"] == 103 * n + 418 == ref["sigma_L"], (n, s["sigma_L"])
        assert s["sites_with_grinding"] == 34 * n + 162 == ref["sites_with_grinding"]
        assert s["grinding_work_sum_2b"] == ref["grinding_work_sum_2b"], (n, s["grinding_work_sum_2b"])
        assert s["site_count"] == ref["site_count"], (n, s["site_count"], ref["site_count"])
        assert s["multi_site_runs"] == 16 == ref["multi_site_runs"]
        assert s["max_run_rate_log2"] <= -TARGET + 1e-12


def check_layout():
    for n in range(17, 33):
        for l in range(1, n + 1):
            lay = layout(n, l)
            if l <= n - 1:
                assert lay["n_G"] == n + 8 + (l >= n - 4), (n, l, lay)
            else:
                assert lay["n_G"] == n + 10, (n, l, lay)          # l = n: N = 2^(n+3), admitted where the backend has that row (M4)
            assert lay["gap_before_PI"] == {1: 192, 2: 384, 3: 768, 4: 512}.get(l, 0), (n, l, lay)
            assert lay["cpu_bases_unchanged"] == (l <= n - 6), (n, l, lay)
        lay0 = layout(n, 0)
        assert lay0["n_G"] == n + 8 and lay0["used_bits"] == CPU_BITS * 2 ** n + PI_BITS


def check_frontend(n, l, P, lg, s):
    assert s["max_run_rate_log2"] <= -TARGET + 1e-12, (n, l, P, s["max_run_rate_log2"])
    assert all(x["rate_log2"] <= -TARGET + 1e-12 for x in lg.sites), (n, l, P)
    if 17 <= n <= 32:
        assert s["sigma_L"] == closed_form(n, l, P), (n, l, P, s["sigma_L"])
        assert s["multi_site_runs"] == (16 if P == 0 else 28), (n, l, P, s["multi_site_runs"])
    elif 9 <= n <= 16 and P != 0:
        assert s["multi_site_runs"] == 27, (n, l, P, s["multi_site_runs"])


# Operation sets with written-out sub-ledgers: the full set, MUL only, bignum-mul's image (MUL, MULHU),
# divrem's image (every division, MULH, MULHSU, MULW), DIV only, DIVU only, and an RV64I image.
OP_SETS = {"1fff": FULL, "0001": 0x0001, "0009": 0x0009, "1ff6": 0x1FF6, "0020": 0x0020, "0040": 0x0040,
           "0000": 0x0000}
# Full site lists for the census configurations (n, l, P) of crates/magnetar/tests/fs_census_rv64imac.rs (removed
# with the raw RV64IMAC proof path).
CENSUS = [(12, 8, FULL), (12, 11, FULL), (12, 8, 0x0001), (12, 11, 0x0001), (12, 8, 0x0009), (12, 11, 0x0009),
          (12, 11, 0x1FF6), (12, 8, 0x0040), (12, 11, 0x0040), (12, 11, 0x0020), (12, 0, 0x0000), (13, 0, 0x0000)]


def entry_for(n, l, P, pcs, with_sites):
    lg = frontend_sites(n, l, P=P)
    s = summary(lg)
    check_frontend(n, l, P, lg, s)
    lay = layout(n, l)
    p = pcs[str(lay["log_carriers"])]
    comb = s["sigma_L"] / 2 ** 128 + p["interactive_error_num"] / p["interactive_error_den"]
    e = dict(layout=lay, summary={k: v for k, v in s.items() if k != "multi_site_squeeze_runs"},
             pcs=dict(log_carriers=lay["log_carriers"], site_count=p["site_count"],
                      interactive_error_log2=p["interactive_error_log2"], min_margin_bits=p["min_margin_bits"]),
             combined_interactive_log2=math.log2(comb))
    if with_sites:
        e["sites"] = lg.sites
        e["multi_site_squeeze_runs"] = s["multi_site_squeeze_runs"]
    return e


def headline(out):
    """The figures the prose of delta-rv64m.tex quotes, as TeX macro name -> text, taken from the ledger."""
    a = closed_form(18, 1) - closed_form(17, 1)
    b = closed_form(17, 2) - closed_form(17, 1)
    c = closed_form(17, 1) - 17 * a - b
    a0 = closed_form(18, 0, 0) - closed_form(17, 0, 0)
    census = {(e["n"], e["l"], e["P"]): e["summary"] for e in out["census"]}
    s2220 = out["frontend"][22][20]["summary"]
    # Images with M operations (n = 17..24): the full set and the written-out sub-ledgers.
    m_ops = [(l, e) for d in out["frontend"].values() for l, e in d.items()]
    m_ops += [(l, e) for key, d in out["op_sets"].items() if key != "0000" for dl in d.values() for l, e in dl.items()]
    rv64i = [d[0] for d in out["op_sets"]["0000"].values()]
    impl = [e for l, e in m_ops if l >= L_MIN]
    every = [e for _, e in m_ops]

    def fe(es):
        return [e["summary"]["interactive_error_log2"] for e in es]

    def co(es):
        return [e["combined_interactive_log2"] for e in es]

    return dict(vtCfN=a, vtCfL=b, vtCfC=c, vtCfZeroN=a0, vtCfZeroC=closed_form(17, 0, 0) - 17 * a0,
                vtRuns=s2220["multi_site_runs"], vtRunsSmall=census[(12, 8, "1fff")]["multi_site_runs"],
                vtRunsZero=rv64i[0]["summary"]["multi_site_runs"],
                vtSmallEight=census[(12, 8, "1fff")]["sigma_L"], vtSmallEleven=census[(12, 11, "1fff")]["sigma_L"],
                vtSigmaTT=s2220["sigma_L"], vtErrTT=f"{s2220['interactive_error_log2']:.3f}",
                vtErrTTshort=f"{s2220['interactive_error_log2']:.2f}", vtGrindTT=s2220["grinding_work_sum_2b"],
                vtGrindTTnoDiv=out["op_sets"]["0009"][22][20]["summary"]["grinding_work_sum_2b"],
                vtGrindTTzero=out["op_sets"]["0000"][22][0]["summary"]["grinding_work_sum_2b"],
                vtFeLo=f"{min(fe(impl)):.2f}", vtFeHi=f"{max(fe(impl)):.2f}",
                vtCoLo=f"{min(co(impl)):.2f}", vtCoHi=f"{max(co(impl)):.2f}",
                vtFeLoAll=f"{min(fe(every)):.2f}", vtCoLoAll=f"{min(co(every)):.2f}",
                vtFeZeroLo=f"{min(fe(rv64i)):.2f}", vtFeZeroHi=f"{max(fe(rv64i)):.2f}",
                vtCoZeroLo=f"{min(co(rv64i)):.2f}", vtCoZeroHi=f"{max(co(rv64i)):.2f}")


# First column of the class table, by (multiplication?, division?, signed division?).
CLASS_NAMES = {(True, True, True): "multiplication, signed division (full set, divrem's)",
               (True, True, False): "multiplication, unsigned division only",
               (False, True, True): "signed division, no multiplication",
               (False, True, False): "unsigned division only",
               (True, False, False): "multiplication, no division (MUL; bignum-mul's MUL, MULHU)"}


def class_table_rows(class_rows):
    rows = []
    for c in sorted(class_rows, key=lambda c: (not c["has_division"], not c["has_multiplication"],
                                                not c["has_signed_division"])):
        name = CLASS_NAMES[(c["has_multiplication"], c["has_division"], c["has_signed_division"])]
        kappas = ",".join(f"\\kappa_{w}" for w in c["dl_m1_kappas"])
        d = c["sigma_L_minus_full"]
        rows.append(f"{name} & ${kappas}$ & {c['m_router_claims']} & ${c['mosaic_claims'].replace(' ', '')}$ & "
                    f"{f'${d}$' if d else 0} & {c['op_sets']}\\\\")
    return rows


def check_quotes(h):
    """The specs' quotes of this ledger's figures, verbatim.

    The specs give current values only, and this ledger's own closed form, run counts and totals (the M extension
    with IntMul: vtCfN/vtCfL/vtCfC, vtRuns, vtRunsSmall, the n = 12 totals, vtSigmaTT; P = 0: vtCfZeroN/vtCfZeroC,
    vtRunsZero) are superseded, so no spec quotes them any more and the lists below are empty:
    - rv64m.md M13 gives the RV64IMAC protocol's closed forms (103n + 81ℓ + 562 + 2·[ℓ ≥ n − 4]; 103n + 428 for
      P = 0), run counts and totals, from ledger-rv64imac.json (bitz.md M13′, rv64imac.md C7);
    - fiat-shamir.md's base tables (ΣL, frontend error, grinding work and sites for an image without M operations)
      are the RV64IMAC protocol's too: ledger_rv64imac.py's check_quotes checks them against ledger-rv64imac.json.
    """
    spec = os.path.join(HERE, "..", "..", "..", "specs", "binary-jolt")
    want = {"fiat-shamir.md": [], "rv64m.md": []}
    for name, quotes in want.items():
        with open(os.path.join(spec, name), encoding="utf-8") as f:
            text = f.read()
        for q in quotes:
            assert q in text, (name, q)


def main():
    check_base()
    check_layout()
    pcs = json.load(open(os.path.join(HERE, "pcs_sites_base.json")))["per_log_carriers"]
    # Every nonempty operation set, grouped by the transcript-relevant part of C_M(n, P).
    classes = {}
    for P in range(1, FULL + 1):
        classes.setdefault(opset_signature(P), []).append(P)
    class_rows = []
    for sig, members in sorted(classes.items(), key=lambda kv: -len(kv[1])):
        rep = members[0]
        for n in range(9, 33):
            for l in range(1, n):
                lg = frontend_sites(n, l, P=rep)
                check_frontend(n, l, rep, lg, summary(lg))
        mc = m_claims(rep)
        class_rows.append(dict(S_DL_M1=list(sig[0]), S_DL_M2=list(sig[1]), op_sets=len(members),
                               representative=f"{rep:04x}", has_multiplication=has(rep, MULS),
                               has_division=has(rep, DV), has_signed_division=has(rep, SD),
                               dl_m1_kappas=kappa_widths(mc["S1"]), dl_m2_kappas=kappa_widths(mc["S2"]),
                               dl_m1_claims=mc["dl_m1"], dl_m2_claims=mc["dl_m2"], m_router_claims=mc["router"],
                               mosaic_claims=f"{74 + mc['mosaic_m']} + n",
                               sigma_L_minus_full=-4 * (not has(rep, DV))))
        # the class is determined by (multiplication?, division?, signed division?)
        assert all((has(P, MULS), has(P, DV), has(P, SD)) == (has(rep, MULS), has(rep, DV), has(rep, SD))
                   for P in members)
    assert len(classes) == 5 and sum(len(m) for m in classes.values()) == FULL
    for n in range(9, 33):
        lg = frontend_sites(n, 0, P=0)
        check_frontend(n, 0, 0, lg, summary(lg))

    out = dict(version="M-extension final (variant A + ROM specialization) + R1 (coverage in the M Router, one Trees M tree)"
                       " + R6 (the M Router's j phase in Trees M's root layer) + R3 (the M Router's t phase in DL-B)",
               target="per-query rate L_run/(2^128 2^gate) <= 2^-128 for every squeeze run",
               L_ram=L_RAM, m_row_bits=M_ROW_BITS, l_min_implementation=L_MIN,
               objects=dict(frontend="specs/binary-jolt/rv64m.md (final) on the base frontend; IntMul "
                                     "(crates/binary-jolt/src/intmul, Track A 72d58130); ROM specialization M15",
                            pcs="akita-B, unchanged (proof bytes identical); "
                                "PCS sites from pcs_sites_base.json (T79 base probe run)"),
               closed_form=dict(full="sigma_L = 103n + 66l + 676 + 2[l >= n-4] (17 <= n <= 32, 1 <= l <= n-1)",
                                specialized="full - 4 if P has no division (17 <= n <= 32)",
                                rv64i="sigma_L = 103n + 422 (P = 0, no M stage, 17 <= n <= 32)",
                                small_n="9 <= n <= 16: Trees M has D = 16 and 27 multi-site runs; no closed form"),
               op_set_classes=class_rows, frontend={}, op_sets={}, census=[])
    for n in range(17, 25):
        out["frontend"][n] = {l: entry_for(n, l, FULL, pcs, l in (1, L_MIN, n - 5, n - 4, n - 2, n - 1))
                              for l in range(1, n)}
    for key, P in OP_SETS.items():
        if P == FULL:
            continue
        out["op_sets"][key] = {n: ({0: entry_for(n, 0, 0, pcs, n == 22)} if P == 0 else
                                   {l: entry_for(n, l, P, pcs, (n, l) == (22, 20)) for l in range(1, n)})
                               for n in range(17, 25)}
    for n, l, P in CENSUS:
        lg = frontend_sites(n, l, P=P)
        s = summary(lg)
        check_frontend(n, l, P, lg, s)
        out["census"].append(dict(n=n, l=l, P=f"{P:04x}", summary={k: v for k, v in s.items()
                                                                     if k != "multi_site_squeeze_runs"},
                                  sites=lg.sites, multi_site_squeeze_runs=s["multi_site_squeeze_runs"]))
    with open(os.path.join(HERE, "ledger-rv64m.json"), "w") as f:
        json.dump(out, f, indent=1)

    sec = os.path.join(os.path.dirname(HERE), "sections")
    rows = []
    for n in (17, 20, 22, 24):
        for l in sorted({1, L_MIN, n - 5, n - 4, n - 2, n - 1}):
            e = out["frontend"][n][l]
            s = e["summary"]
            rows.append(f'{n}&{l}&$2^{{{e["layout"]["log_carriers"]}}}$&{s["site_count"]}&{s["sigma_L"]}&'
                        f'$2^{{{s["interactive_error_log2"]:.2f}}}$&{s["sites_with_grinding"]}&'
                        f'{s["grinding_work_sum_2b"]}&{s["multi_site_runs"]}&'
                        f'$2^{{{e["combined_interactive_log2"]:.2f}}}$\\\\')
    orow = []
    names = {"1fff": "full set", "0001": "MUL", "0009": "MUL, MULHU (bignum-mul)",
             "1ff6": "divrem's set", "0020": "DIV", "0040": "DIVU", "0000": "none (RV64I)"}
    for key in OP_SETS:
        for n, l in ((22, 20), (24, 22)):
            if key == "1fff":
                e = out["frontend"][n][l]
            elif key == "0000":
                e = out["op_sets"][key][n][0]
            else:
                e = out["op_sets"][key][n][l]
            s = e["summary"]
            lstr = "--" if key == "0000" else str(l)
            orow.append(f'\\texttt{{{key}}}&{names[key]}&{n}&{lstr}&$2^{{{e["layout"]["log_carriers"]}}}$&'
                        f'{s["site_count"]}&{s["sigma_L"]}&$2^{{{s["interactive_error_log2"]:.2f}}}$&'
                        f'{s["grinding_work_sum_2b"]}&{s["multi_site_runs"]}&'
                        f'$2^{{{e["combined_interactive_log2"]:.2f}}}$\\\\')
    head = headline(out)
    check_quotes(head)
    print("ok: base reproduced; layout checked (n = 17..32); every nonempty P (5 classes) checked for "
          "n = 9..32, l = 1..n-1; RV64I checked (the specs quote ledger-rv64imac.json's figures: ledger_rv64imac.py checks them)")
    for c in class_rows:
        print(c)
    print("\n".join(rows))
    print("\n".join(orow))


if __name__ == "__main__":
    sys.exit(main())
