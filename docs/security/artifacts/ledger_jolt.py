#!/usr/bin/env python3
"""Fiat-Shamir ledger of the Jolt-compatible parameter set (kinds 0 and 1; the Jolt-compatibility specification).

Extends the RV64IMAC protocol's ledger site by site: Shout on the halfword code table of 2^w_f rows, Next and the
boundary with D.pc_hi, Mosaic's alpha and rounds on the Jolt layout of G, the per-slot Mosaics of the committed
program and trusted-advice slots, the RAM size L, the shared shift/load sumcheck, the lockstep address trees and the EEI registry sites. The checker
compares the remaining sites with the historical RV64IMAC ledger. Self-checks: every site and every squeeze run within 2^-128 per query on the grid of `check_grid`; the
closed forms of `delta_closed_form`; G's layout packing; the ordered claim lists of J13.3; every imported WHIR and
flock row (every site recomputed, every squeeze run at most 2^-129 per query by row_runs); WHIR's per-role parameter
set R (J10.3: its rows from the two WHIR exports, its protocol digest, and its layouts' totals).

Output: ledger-jolt.json, ledger-jolt-census.json (the census cases, J13.3) and the sections' generated tables.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger_rv64m as rv64m  # noqa: E402
import ledger_bitz as bitz  # noqa: E402
import ledger_rv64imac as rv64imac  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FULL = rv64m.FULL
K_LOG2 = 128

W_F_MIN, W_F_MAX = 8, 29          # code-table index width (J9.1): rows 2^w_f, w_pc = w_f + 1 <= 30
PUBLIC_W_F_MAX = 15               # B5: the verifier-rebuilt table only up to 2^15 rows (the RV64IMAC protocol's 2^16 byte rows)
L_MIN, L_MAX = 17, 32             # RAM size range (J14: L >= 17): Trees A's RAM group has D = 32
RV64IMAC_SHOUT_ROUNDS, RV64IMAC_SHOUT_LEAVES, RV64IMAC_SHOUT_D = 16, 16, 16
RV64IMAC_RAM_L = 20
AKITA_ROW_MIN = 18                # smallest certified Akita row (certified-rows.json)
SLOT_CHUNK_BITS = 7               # a carrier is 128 bits
L_G_MIN = 6                       # the general-row prefix's least l_g (J10.2, mtable::L_G_MIN): one 64-row word
M_GENERAL = ("M.R", "M.C1", "M.C2", "M.C3", "M.C4")   # committed on the first 2^l_g rows only (J10.2)


def w_hi(w_pc):
    """B3: D.pc_hi's width: none up to 16 PC bits, else the next power of two above w_pc - 16."""
    return 0 if w_pc <= 16 else 1 << rv64m.ceil_log2(w_pc - 16)


def cpu_components(w_pc, extra=()):
    """B8: the RV64IMAC protocol's per-cycle components (G order) with public-zero halt and cause omitted, D.pc_hi and the per-cycle additions of the EEI and inline parts (name, bits)."""
    comps = [(name, width) for name, width in rv64imac.CPU_COMPONENTS if name not in ("D.halt", "D.cause")]
    h = w_hi(w_pc)
    if h:
        comps.insert(5, ("D.pc_hi", h))      # after D.rest1 in table order; the layout sorts by component size
    comps += list(extra)
    return tuple(comps)


def resolve_l_g(l, l_g):
    """J10.2's general-row prefix: l_g = l for None (the full table, the RV64IMAC protocol's 416-bit rows), 0 without an
    M table, else min(L_G_MIN, l) <= l_g <= l (below L_G_MIN, as on the historical grid's l < 6, only l_g = l)."""
    if l_g is None:
        return l
    assert (l_g == 0) if l == 0 else (min(L_G_MIN, l) <= l_g <= l), (l, l_g)
    return l_g


def layout(n, l=0, lp=0, w_pc=16, u_log_bits=None, extra=(), pi=False, l_g=None):
    """J10.2: the rv64m.md M12 placement rule (sizes descending; ties CPU, M, P.T, U in table order; PI last) on the Jolt
    components. u_log_bits: untrusted advice U of 2^(d+3) bits (J7.2), None without. pi: the RV64IMAC protocol's private input window
    (the historical RV64IMAC protocol only; Jolt has none, J6.5). l_g: the general-row prefix (J10.2): MR, MC1..MC4 on
    2^l_g rows, MQ and MT on 2^l; None is the full table (every M component on 2^l rows, M4)."""
    comps = [(name, bits << n, 0, i) for i, (name, bits) in enumerate(cpu_components(w_pc, extra))]
    if l:
        rows = lambda name: l if l_g is None or name not in M_GENERAL else resolve_l_g(l, l_g)  # noqa: E731
        comps += [(name, bits << rows(name), 1, i) for i, (name, bits) in enumerate(rv64m.M_COMPONENTS)]
    else:
        resolve_l_g(l, l_g)
    if lp:
        comps.append(("P.T", bitz.PT_BITS << lp, 2, 0))
    if u_log_bits is not None:
        comps.append(("U", 1 << u_log_bits, 3, 0))
    comps.sort(key=lambda c: (-c[1], c[2], c[3]))
    base, bases, total = 0, {}, 0
    for name, size, _, _ in comps + ([("PI", rv64m.PI_BITS, 4, 0)] if pi else []):
        base = -(-base // size) * size
        bases[name] = base
        base += size
        total += size
    n_g = rv64m.ceil_log2(base)
    return dict(used_bits=base, component_bits=total, gap_bits=base - total, n_G=n_g, log_carriers=n_g - 7,
                crosses=(n_g > n + 8), spare_bits=(1 << (n + 8)) - base, bases=bases)


MOSAIC_CPU_RV64IMAC = 72                     # The RV64IMAC protocol's Mosaic list without M operations (README 7.2 as amended by C6)


def mosaic_cpu(L, w_f, w_hi_, u_present):
    """J13.3: Jolt's Mosaic list without M operations, item by item: (1) Spartan Z_b on the direct blocks, 5 + D.pc_hi;
    (2) Next and the entry boundary (pc, pc_hi); (3) store: Inc_ram(nu), memory_access; (4) RAM Twist: U's two claims (if U), Inc_ram at the two
    value points and at r_o; (5) Trees A: three shared offset bits; (6) DL-A: carry[3..3+L), memory_access;
    (7) register Twist: 4; (8) DL-C: static_trap, mem_fault, we; (9) Shout tree: pc bits 1..w_f."""
    k = 1 if w_hi_ else 0
    return ((5 + k) + 2 * (1 + k) + 2 + (3 + (2 if u_present else 0)) + 3 + (L + 1) + 4 + 3 + w_f)


def shout_tree_d(w_f):
    return 1 << rv64m.ceil_log2(w_f)


def tree_loss(d_log, n):
    """A product-tree group of D = 2^d_log (README 5.0): 3 (d n + d (d - 1) / 2) + 2 d."""
    return 3 * (d_log * n + d_log * (d_log - 1) // 2) + 2 * d_log


# J13.1, J13.2: the M lane. With an M table (l != 0 here, mtable::NO_TABLE in the code) the M block runs on a transcript
# instance of its own. The main transcript squeezes sigma_M first (the fork), the lane runs the M block and squeezes its
# digest delta_M, and the main transcript receives delta_M right before DL-B's first gamma (the join). Sites keep their
# serial position; each carries its instance ("transcript"), and runs are formed per instance (ledger_bitz.runs).
MBLOCK_STAGES = ("M-Spartan", "M product", "M pairs", "DL-M1", "DL-M2", "M16 single-table row merge")
M_LANE_FORK = ("M lane fork", "sigma_M (4)")
M_LANE_DIGEST = ("M lane digest", "delta_M (4)")
M_LANE_WORDS = 4                  # sigma_M and delta_M: 4 K elements each; delta_M is sent on main before DL-B's gamma
# A layer's last kappa grinds for its run with the next stage's gamma (ledger_rv64m.kappa_sites, which labels it so).
# The lanes end three such runs early, and their labels say so; the loss, grinding and freshness stay the serial ones.
# DL-B's kappa_4 is answered at its own address: e_P (with a pair table) or the Trees M fork label (without one) is
# absorbed before sigma_TM; the census run, which ignores labels, adds sigma_TM and register's gamma without a pair table.
SERIAL_LAST_KAPPA = " (last; run with the next gamma: {})"
LANE_LAST_KAPPA = {
    "DL-A broadcast": " (last; run alone, delta_M is received before the next gamma: {})",
    "DL-M2": " (last; run with delta_M: {})",
    "DL-B + M Router": " (last; its own address, before e_P or the Trees M fork label: {})",
}


# J13.1, J13.2: the Trees M lane. With an M table Trees M, and with a pair table the pair table's tree after it, run on a
# third instance: the main transcript squeezes sigma_TM right after DL-B's last site (kappa_4), or after e_P with a pair
# table (the fork), the lane runs the trees and squeezes its digest delta_TM, and the main transcript receives delta_TM
# right before Mosaic's alpha (the join).
TREES_M_STAGES = ("Trees M", "Trees M pair")
TREES_M_LANE_FORK = ("Trees M lane fork", "sigma_TM (4)")
TREES_M_LANE_DIGEST = ("Trees M lane digest", "delta_TM (4)")
LANE_SITES = (M_LANE_FORK, M_LANE_DIGEST, TREES_M_LANE_FORK, TREES_M_LANE_DIGEST)


def physical_runs(lg):
    """The physical addresses (model.tex): the squeeze runs split at every absorbed label. Each lane's fork squeeze (on
    main) and digest squeeze (on the lane) follow a label (J13.1); a join's label is followed by the digest, a message,
    which already starts a run. The census runs (bitz.runs) group draws across labels, as the recorder does; the rates
    gated per query are these addresses'. Without an M table the two coincide."""
    return bitz.runs(lg, split=lambda s: (s["stage"], s["role"]) in LANE_SITES)


def has_m_lane(l):
    """A proof has an M lane iff it has an M table (J13.1); it then has a Trees M lane too."""
    return l != 0


def lane_label(site):
    """A last kappa whose run a lane ends (LANE_LAST_KAPPA): DL-A's runs alone, DL-B's first gamma being fresh after
    the join; DL-M2's, without the row merge, runs with delta_M (loss 0); DL-B's kappa_4 is answered at its own address,
    Trees M's first gamma being on the Trees M lane. The number is the loss of the kappa's run (its address for
    kappa_4)."""
    serial_text = SERIAL_LAST_KAPPA.format(site["loss"] + 1)
    assert site["role"].startswith("kappa") and site["role"].endswith(serial_text), site
    return dict(site, role=site["role"][:-len(serial_text)] + LANE_LAST_KAPPA[site["stage"]].format(site["loss"]))


def is_lane_label(site):
    text = LANE_LAST_KAPPA.get(site["stage"])
    return text is not None and site["role"].endswith(text.format(site["loss"]))


def serial_label(site):
    """lane_label's inverse: the serial ledger's label."""
    if not is_lane_label(site):
        return site
    lane_text = LANE_LAST_KAPPA[site["stage"]].format(site["loss"])
    return dict(site, role=site["role"][:-len(lane_text)] + SERIAL_LAST_KAPPA.format(site["loss"] + 1))


def row_merge(n, l, lp):
    """ledger_bitz.frontend_sites: the single table's row merge runs with a pair table while l <= n - 3 (M16.3)."""
    return bool(lp) and l + 3 <= n


def m_lane(lg, l):
    """Every site on its transcript instance; with an M table:
    - sigma_M first on main: loss 0, not fresh (a label is not a message, and the census frame starts at the
      frontend), so it starts the main instance's first run;
    - the M block's sites on the lane, at their serial place;
    - delta_M right after the M block's last site: loss 0, fresh iff the lane's last stage receives after its last
      draw (the row merge's k values at r*); after DL-M2's last kappa nothing is sent, so delta_M joins its run;
    - DL-B's first gamma fresh: delta_M, 4 words, is received before it on main ("message_words");
    - the last kappas whose runs this ends relabelled (lane_label): DL-A's, and DL-M2's without the row merge."""
    sites = [dict(s, transcript=bitz.MAIN) for s in lg.sites]
    if not has_m_lane(l):
        lg.sites = sites
        return lg
    at = [i for i, s in enumerate(sites) if s["stage"].startswith(MBLOCK_STAGES)]
    assert at and at == list(range(at[0], at[-1] + 1)), "the M block's sites are contiguous"
    assert sites[at[0] - 1]["stage"] == "shift/load Routers" and sites[at[-1] + 1]["stage"] == "5.5 store", at
    for i in at:
        sites[i]["transcript"] = bitz.M_LANE
    last = sites[at[-1]]
    merged = last["stage"].startswith("M16")
    assert merged or (last["stage"] == "DL-M2" and last["role"].startswith("kappa")), last
    two = bitz.Ledger()
    two.add(*M_LANE_FORK, 0, m=M_LANE_WORDS, b=0, fresh=False,
            note="the fork: the frontend's first squeeze, on main after the commitments (a backend's commitment-time "
                 "exchange, as WHIR's, precedes it; J13.1 item 3a); the lane's seed")
    two.add(*M_LANE_DIGEST, 0, m=M_LANE_WORDS, b=0, fresh=merged,
            note="the lane's digest, after its last message; sent on main before DL-B's gamma (the join)")
    fork, digest = dict(two.sites[0], transcript=bitz.MAIN), dict(two.sites[1], transcript=bitz.M_LANE)
    dl_b = next(i for i, s in enumerate(sites) if s["stage"].startswith("DL-B"))
    g = sites[dl_b]
    assert g["role"].startswith("gamma") and not g["fresh"] and g["loss"] == 1 and g["grind_bits"] == 0, g
    sites[dl_b] = dict(g, fresh=True, message_words=M_LANE_WORDS)
    sites[dl_b - 1] = lane_label(sites[dl_b - 1])
    if not merged:
        sites[at[-1]] = lane_label(last)
    lg.sites = [fork] + sites[:at[-1] + 1] + [digest] + sites[at[-1] + 1:]
    return lg


def trees_m_lane(lg, l, lp, w_f):
    """After m_lane; with an M table:
    - sigma_TM on main right after DL-B's last site (kappa_4), or after e_P with a pair table: loss 0, fresh iff e_P is
      received after kappa_4; without a pair table it joins kappa_4's run in the census convention (labels are not
      recorded), while physically the fork label starts the address of sigma_TM and register's gamma (J13.3,
      physical_runs), both addresses asserted within target here;
    - kappa_4 relabelled (lane_label): its address is its own;
    - the trees' sites (Trees M, then Trees M pair) on the Trees M lane, at their serial place; their first gamma is
      not fresh (nothing is received on the lane before it), every other site keeps its freshness;
    - delta_TM right after the last tree site: loss 0, fresh (after the last tree's n leaf values);
    - register's first gamma not fresh: nothing is absorbed on main between sigma_TM and it;
    - Mosaic's alpha fresh as before, with the Shout tree's w_f leaf values and then delta_TM, 4 words, received
      before it ("message_words" = w_f + 4)."""
    if not has_m_lane(l):
        return lg
    sites = list(lg.sites)
    at = [i for i, s in enumerate(sites) if s["stage"] in TREES_M_STAGES]
    assert at and at == list(range(at[0], at[-1] + 1)), "the trees' sites are contiguous"
    assert sites[at[0] - 1]["stage"] == "DL-B + M Router", sites[at[0] - 1]
    first, reg = sites[at[0]], sites[at[-1] + 1]
    assert first["stage"] == "Trees M" and first["role"].endswith("batching gamma") and first["fresh"] == (lp != 0), (lp, first)
    assert reg["stage"] == "5.6 register Twist" and reg["role"].startswith("read/write batching gamma") and reg["fresh"] \
        and reg["loss"] == 1 and reg["grind_bits"] == 0, reg
    mosaic = [i for i, s in enumerate(sites) if (s["stage"], s["role"]) == ("7.2 Mosaic", "alpha")]
    assert len(mosaic) == 1 and sites[mosaic[0]]["fresh"] and "message_words" not in sites[mosaic[0]], mosaic
    kappa_4 = sites[at[0] - 1]
    assert kappa_4["multiplicity"] == 1 and reg["multiplicity"] == 1, (kappa_4, reg)
    # The pair-free physical addresses, each at its own rate (the census run does not bound the fork address's).
    assert bitz.within_target(kappa_4["loss"], kappa_4["grind_bits"], kappa_4["field"]), \
        ("kappa_4's address, before the Trees M fork label, above 2^-128", kappa_4)
    assert bitz.within_target(reg["loss"], 0, reg["field"]), \
        ("the Trees M fork address (sigma_TM, loss 0 and no grinding, then register's gamma) above 2^-128", reg)
    two = bitz.Ledger()
    two.add(*TREES_M_LANE_FORK, 0, m=M_LANE_WORDS, b=0, fresh=lp != 0,
            note="the fork: on main right after DL-B's last site (kappa_4), or after e_P with a pair table; the Trees M "
                 "lane's seed")
    two.add(*TREES_M_LANE_DIGEST, 0, m=M_LANE_WORDS, b=0, fresh=True,
            note="the lane's digest, after the last tree's leaf values; sent on main before Mosaic's alpha (the join)")
    fork, digest = dict(two.sites[0], transcript=bitz.MAIN), dict(two.sites[1], transcript=bitz.TREES_M_LANE)
    for i in at:
        sites[i] = dict(sites[i], transcript=bitz.TREES_M_LANE)
    sites[at[0]] = dict(sites[at[0]], fresh=False)
    sites[at[0] - 1] = lane_label(kappa_4)
    sites[at[-1] + 1] = dict(reg, fresh=False)
    sites[mosaic[0]] = dict(sites[mosaic[0]], message_words=w_f + M_LANE_WORDS)
    lg.sites = sites[:at[0]] + [fork] + sites[at[0]:at[-1] + 1] + [digest] + sites[at[-1] + 1:]
    return lg


def check_lanes(sites, n, l, lp, w_f):
    """Both lanes' structure, asserted before any projection. The M lane: one fork and one digest site with an M table,
    none without; every site on the lane iff it is the M block's or the digest; the digest right after the M block,
    fresh iff the row merge ran; DL-B's first gamma fresh; the lanes' labels (lane_label) on exactly DL-A's last kappa,
    right before that gamma, without the row merge DL-M2's, right before delta_M, and DL-B's kappa_4, right before
    sigma_TM. The Trees M lane: one sigma_TM site on main right after DL-B's last site, fresh iff l' != 0, and one
    delta_TM site on the Trees M lane right after the last tree site, fresh, loss 0; the Trees M lane holding exactly
    the trees' sites and delta_TM; Trees M's first gamma and register's first gamma not fresh. message_words on exactly
    DL-B's first gamma (4) and Mosaic's alpha (w_f + 4). Returns the indices of DL-B's first gamma, register's first
    gamma and Trees M's first gamma (None without an M table)."""
    key = lambda s: (s["stage"], s["role"])  # noqa: E731
    forks = [i for i, s in enumerate(sites) if key(s) == M_LANE_FORK]
    digests = [i for i, s in enumerate(sites) if key(s) == M_LANE_DIGEST]
    tm_forks = [i for i, s in enumerate(sites) if key(s) == TREES_M_LANE_FORK]
    tm_digests = [i for i, s in enumerate(sites) if key(s) == TREES_M_LANE_DIGEST]
    worded = [i for i, s in enumerate(sites) if "message_words" in s]
    labelled = [i for i, s in enumerate(sites) if is_lane_label(s)]
    if not has_m_lane(l):
        assert not forks and not digests and not tm_forks and not tm_digests and not worded and not labelled, (n, l)
        assert all(s["transcript"] == bitz.MAIN for s in sites), (n, l)
        return None
    assert forks == [0] and len(digests) == 1, (n, l, forks, digests)
    assert len(tm_forks) == 1 and len(tm_digests) == 1, (n, l, tm_forks, tm_digests)
    lane = [i for i, s in enumerate(sites) if s["stage"].startswith(MBLOCK_STAGES)] + digests
    trees = [i for i, s in enumerate(sites) if s["stage"] in TREES_M_STAGES]
    assert [i for i, s in enumerate(sites) if s["transcript"] == bitz.M_LANE] == lane, (n, l)
    assert [i for i, s in enumerate(sites) if s["transcript"] == bitz.TREES_M_LANE] == trees + tm_digests, (n, l, lp)
    assert all(sites[i]["transcript"] == bitz.MAIN for i in range(len(sites)) if i not in lane + trees + tm_digests), (n, l)
    d = sites[digests[0]]
    assert digests[0] == lane[-2] + 1 and d["fresh"] == row_merge(n, l, lp) and d["loss"] == 0, (n, l, lp, d)
    f = sites[0]
    assert (f["fresh"], f["loss"], f["grind_bits"], f["elements"]) == (False, 0, 0, M_LANE_WORDS), f
    dl_b = next(i for i, s in enumerate(sites) if s["stage"].startswith("DL-B"))
    mosaic = next(i for i, s in enumerate(sites) if key(s) == ("7.2 Mosaic", "alpha"))
    assert worded == [dl_b, mosaic], (n, l, worded, dl_b, mosaic)
    g = sites[dl_b]
    assert g["role"].startswith("gamma") and g["fresh"] and g["message_words"] == M_LANE_WORDS, g
    assert sites[dl_b - 1]["stage"] == "DL-A broadcast", sites[dl_b - 1]
    t = tm_forks[0]
    assert labelled == ([] if row_merge(n, l, lp) else [lane[-2]]) + [dl_b - 1, t - 1], (n, l, lp, labelled)
    assert sites[t - 1]["stage"] == "DL-B + M Router" and trees[0] == t + 1 and tm_digests[0] == trees[-1] + 1, (n, l, t)
    tf, td = sites[t], sites[tm_digests[0]]
    assert (tf["fresh"], tf["loss"], tf["grind_bits"], tf["elements"]) == (lp != 0, 0, 0, M_LANE_WORDS), tf
    assert (td["fresh"], td["loss"], td["grind_bits"], td["elements"]) == (True, 0, 0, M_LANE_WORDS), td
    reg = tm_digests[0] + 1
    assert sites[reg]["stage"] == "5.6 register Twist" and sites[reg]["role"].startswith("read/write batching gamma") \
        and not sites[reg]["fresh"], sites[reg]
    assert not sites[trees[0]]["fresh"], sites[trees[0]]
    assert sites[mosaic]["fresh"] and sites[mosaic]["message_words"] == w_f + M_LANE_WORDS, sites[mosaic]
    return dict(dl_b=dl_b, register=reg, trees_m=trees[0])


def serial(sites, n, l, lp, w_f):
    """The serial projection the RV64IMAC comparisons take (after check_lanes' assertions): sigma_M, delta_M, sigma_TM
    and delta_TM dropped, "transcript" and "message_words" stripped, the serial labels back (serial_label). Returns the
    projected sites, DL-B's first gamma among them (None without an M table), and the projected sites the Trees M lane
    makes not fresh: register's first gamma and, with a pair table, Trees M's first gamma (empty without an M table)."""
    at = check_lanes(sites, n, l, lp, w_f) or {}
    unfresh = [at[k] for k in ("register", "trees_m") if k in at and (k == "register" or lp != 0)]
    out, gamma, unfreshed = [], None, []
    for i, s in enumerate(sites):
        if (s["stage"], s["role"]) in LANE_SITES:
            continue
        out.append(serial_label({k: v for k, v in s.items() if k not in ("transcript", "message_words")}))
        if i == at.get("dl_b"):
            gamma = out[-1]
        if i in unfresh:
            unfreshed.append(out[-1])
    return out, gamma, unfreshed


def frontend_sites(n, l=0, P=0, lp=0, w_f=15, L=RV64IMAC_RAM_L, program=None, ta=None, u_log_bits=None, extra=(),
                   r1=None, registry=None, l_g=None):
    """The Jolt frontend sites (the program part plus L), from rv64imac.frontend_sites(n, l, P_e, lp).

    l_g: the general-row prefix (J10.2; None: l_g = l). It changes no site but Mosaic's n_G rounds (through G's layout);
    the claim conversion of J10.4 sends and samples nothing.

    program: None (public table, w_f <= 15) or (n_P, m_P): the committed program slot's variable count (log2 of its
    padded bits) and its claim count. ta: None or (n_T, m_T) for the trusted-advice slot (the EEI's claims).

    P_e = P if l else 0, the effective operation set (J13.2, J13.3): this parameter set admits l = 0 for every P (a run
    without M cycles, J2.3), and such a run has no M stage, no M component in G and Shout without the M Router's claim,
    which are P = 0's sites; Spartan's mcov claim is checked against the public zero column, as for P = 0. P itself is
    data (the program key and the statement digest), not a site. The RV64IMAC protocol's ledgers keep their own
    admission (l = 0 iff P = 0), so every call into them takes P_e."""
    assert W_F_MIN <= w_f <= W_F_MAX, w_f
    assert L_MIN <= L <= L_MAX, L
    assert program is not None or w_f <= PUBLIC_W_F_MAX, (w_f, "a table above 2^15 rows is committed (B5)")
    w_pc = w_f + 1
    h = w_hi(w_pc)
    assert rv64m.ceil_log2(h) <= 4, h
    P = P if l else 0
    old = rv64imac.frontend_sites(n, l, P=P, lp=lp, r1=r1 or rv64imac.BITZ_RULE)
    lg = bitz.Ledger()
    seen = dict(mu=0, boundary=0, shout=0, tree=0, alpha=0, rounds=0, ram=0, ramtree=0)
    d_s = rv64m.ceil_log2(shout_tree_d(w_f))
    lay = layout(n, l, lp, w_pc, u_log_bits, extra, l_g=l_g)
    for site in old.sites:
        site = dict(site)
        st, role = site["stage"], site["role"]
        if st == "Trees B" and registry is not None:
            continue
        if st == "5.1 Spartan" and role not in ("rho (6)", "inner rounds"):
            if role.startswith("tau"):
                lg.add(st, "cycle and high-row point, row-family coefficient", n + 6, m=n + 6)
                for label, loss, count, words in (("four-row skip", 8, 1, 4),
                                                  ("shared row rounds", 3, 5, 2),
                                                  ("shared cycle rounds", 3, n, 2)):
                    lg.add(st, label, loss, rounds=count, degree=loss)
                    lg.sites[-1]["round_message_words"] = words
            continue
        if st == "5.2 Next" and role == "mu (3)":
            site["elements"] = 1 + bool(h)
            site["role"] = "mu (pc, pc_hi)" if h else "mu (pc)"
            seen["mu"] += 1
        elif st == "5.2 Next" and role == "boundary bit points":
            assert site["elements"] == 6 and site["loss"] == 4
            site["elements"] = 4 + rv64m.ceil_log2(h)
            site["note"] = "entry PC: loss max(4, log2 w_hi) = 4"
            seen["boundary"] += 1
        elif st in ("5.3 shift Router", "5.4 load Router"):
            if st == "5.3 shift Router" and role.startswith("h, s, i"):
                combined = "shift/load Routers"
                lg.add(combined, "shift prefix rounds", 2, rounds=2, degree=2)
                lg.add(combined, "last shift prefix round", 2, b=2, degree=2)
                lg.add(combined, "mix shift residual and load claim", 1, b=0, fresh=False)
                lg.add(combined, "shared small-variable rounds", 2, rounds=12, degree=2)
                lg.add(combined, "shared cycle rounds", 4, rounds=n, degree=4)
            continue
        elif st == "5.7 RAM Twist" and role == "address rounds":
            assert site["multiplicity"] == RV64IMAC_RAM_L
            site["multiplicity"] = L
            seen["ram"] += 1
        elif st == "Trees A" and role.startswith("product-tree"):
            if not seen["ramtree"]:
                depths = [rv64m.ceil_log2(L), 3, 2, 2]
                for step in range(max(depths)):
                    active = sum(d > step for d in depths)
                    # The merge sends its value before step 0. At later steps an opening
                    # separates sigma from gamma exactly when a tree has just finished.
                    lg.add(st, f"layer {step} batching gamma", 1, m=active, b=0,
                           fresh=(step == 0 or step in depths))
                    lg.add(st, f"layer {step} rounds", 3, rounds=n + step, degree=3)
                    lg.add(st, f"layer {step} sigma", 1, m=active, b=1)
            seen["ramtree"] += 1
            continue
        elif st == "5.8 Shout" and role == "address rounds":
            assert site["multiplicity"] == RV64IMAC_SHOUT_ROUNDS
            site["multiplicity"] = w_f
            site["note"] = f"the prover: 2^{w_f} rows, fetch index pc'[1:{w_f + 1}]"
            seen["shout"] += 1
        elif st == "Shout tree":
            if seen["tree"] == 0:
                if registry is not None and program is not None:
                    rv64m.tree_group(lg, "Program register selectors", 8, 3, w_f)
                    for leaf_site in lg.sites[-9:]:
                        leaf_site.setdefault("field", "K")
                        leaf_site.setdefault("kind", "site")
                rv64m.tree_group(lg, "Shout tree", 1 << d_s, 1, n)
                for s in lg.sites[-3 * d_s:]:
                    s.setdefault("field", "K")
                    s.setdefault("kind", "site")
            seen["tree"] += 1
            continue
        elif st == "7.2 Mosaic" and role == "alpha":
            if registry is None:
                site["elements"] += (3 if h else 0) + (w_f - RV64IMAC_SHOUT_LEAVES) - 11
            else:
                # J13.3's Jolt list: the RV64IMAC protocol's M and design C claims (site["elements"] - 72) on top of the CPU part
                # mosaic_cpu(L, w_f, w_hi, U present).
                site["elements"] += mosaic_cpu(L, w_f, h, u_log_bits is not None) - MOSAIC_CPU_RV64IMAC
                site["role"] = "alpha"
            seen["alpha"] += 1
        elif st == "7.2 Mosaic" and role.startswith("rounds"):
            site["multiplicity"] = lay["n_G"]
            seen["rounds"] += 1
        lg.sites.append(site)
    assert seen["tree"] == 3 * 4, seen                    # The RV64IMAC protocol's D = 16 group: 4 layers x (gamma, rounds, sigma)
    assert all(seen[k] == 1 for k in ("mu", "boundary", "shout", "alpha", "rounds", "ram")), seen
    assert seen["ramtree"] == 3 * (2 + 3 + 5), seen       # the RV64IMAC D=4, D=8 and D=32 groups
    a_deltas(lg, n, l, P, lp, None if registry is None else dict(registry, L=L))
    c_deltas(lg, n, l, P, lp)
    for name, slot in (("7.4 program slot Mosaic", program), ("7.4 trusted-advice slot Mosaic", ta)):
        if slot is None:
            continue
        n_s, m_s = slot
        if m_s == 1 and name.startswith("7.4 trusted"):
            continue                                      # pass-through needs a single whole-slot claim (B7)
        lg.add(name, f"alpha ({m_s} claims)", 1, m=m_s, b=0, fresh=True,
               note="fresh: the previous slot's value (v_G or v_S) was absorbed")
        lg.add(name, f"rounds ({n_s} logical variables)", 2, rounds=n_s, degree=2)
    return trees_m_lane(m_lane(lg, l), l, lp, w_f)


A_REGISTRY = dict(register_cells=128, dl_c_claims=5, dl_a_extra=0, ram_gamma=5, val_beta=2, final_ram_window_log=None)


def a_deltas(lg, n, l, P, lp, registry=None):
    """J6.5 and J8.4 add one register address round and the joint RAM point.
    The joint point has n + v + 6 coordinates. Five coefficients batch the
    read, protection, output and domain claims. Step 2 batches two values.
    DL-A takes the Spartan address and the L leaves of one RAM address tree."""
    if registry is None:
        return lg
    v = registry["final_ram_window_log"]
    out = []
    for site in lg.sites:
        st, role = site["stage"], site["role"]
        if st == "5.6 register Twist" and role == "address rounds":
            assert site["multiplicity"] == 6
            site = dict(site, multiplicity=7, note="Jolt: K = 128 cells (J8.4)")
        elif st == "DL-C broadcast" and role.startswith("gamma"):
            site = dict(site, elements=registry["dl_c_claims"], role=f"gamma ({registry['dl_c_claims']} claims)")
        elif st == "DL-A broadcast" and role.startswith("gamma"):
            k = 1 + registry["L"] + registry["dl_a_extra"]
            # the label follows claim_lists' production order (J13.3).
            site = dict(site, elements=k, role=f"gamma ({k} claims: ramaddr Z_b and the L leaves)")
        elif st == "5.8 Shout" and role == "gamma":
            site = dict(site, elements=site["elements"] + 4, role="gamma (decoded fields and four register selectors)")
        elif st == "5.7 RAM Twist" and role == "read batching gamma":
            assert site["fresh"]
            length = n + v + 6
            bits = rv64m.ceil_log2(length + 1)
            out.append(dict(site, role="RAM region and output points", loss=length, elements=length,
                            grind_bits=bits, fresh=True, rate_log2=math.log2(length) - K_LOG2 - bits,
                            note="Cycle, output address and word-bit coordinates before the read batch"))
            site = dict(site, elements=registry["ram_gamma"], fresh=False,
                        role="read batching gamma (2 reads, protection, output, domain)")
        out.append(site)
    lg.sites = out
    return lg


def a_closed_form(n, registry, w_f=15, committed=False):
    """EEI sites and direct bytecode authentication of the register selectors."""
    if registry is None:
        return 0
    # Remove the WA merge and three trace-domain tree layers. Committed
    # programs authenticate the three final selectors over bytecode rows.
    return (2 + n + registry["final_ram_window_log"] + 6 - (1 + 2 * n) - tree_loss(3, n)
            + (tree_loss(3, w_f) if committed else 0))


def c_deltas(lg, n, l, P, lp):
    """the inlines' sites (inline route a+ rows, virtual rows): the identity until the inlines' section fixes them."""
    return lg


def delta_closed_form(n, l, P, lp, w_f, L, program, ta, u_log_bits=None, extra=(), l_g=None):
    """sigma_L(the prover, the program part) - sigma_L(the RV64IMAC protocol) at the same (n, l, P, lp), in closed form (B10);
    the prover's n_G at the general-row prefix l_g."""
    d_s = rv64m.ceil_log2(shout_tree_d(w_f))
    dg = layout(n, l, lp, w_f + 1, u_log_bits, extra, l_g=l_g)["n_G"] - rv64imac.layout(n, l, lp)["n_G"]
    d_l = rv64m.ceil_log2(L)
    d = (2 * (w_f - RV64IMAC_SHOUT_ROUNDS) + tree_loss(d_s, n) - tree_loss(4, n) + 2 * dg + 2 * (L - RV64IMAC_RAM_L)
         + tree_loss(d_l, n) - tree_loss(5, n))
    if program is not None:
        d += 1 + 2 * program[0]
    if ta is not None and ta[1] != 1:
        d += 1 + 2 * ta[0]
    # The shared CPU outer saves 20. The two shorter address-tree groups
    # disappear and the shift/load batch saves 12 quadratic and n quartic
    # rounds, at the cost of one additional mixing coefficient.
    return d - 20 - tree_loss(2, n) - tree_loss(3, n) - (23 + 4 * n)


def grinding_delta(n, l, lp, w_f, L, program, ta, u_log_bits=None, extra=(), l_g=None):
    """Sites with >= 1 grinding bit, the prover (the program part) minus the RV64IMAC protocol."""
    d_s = rv64m.ceil_log2(shout_tree_d(w_f))
    rounds = lambda d: d * n + d * (d - 1) // 2 + d          # noqa: E731  tree rounds + sigma sites (1 bit)
    dg = layout(n, l, lp, w_f + 1, u_log_bits, extra, l_g=l_g)["n_G"] - rv64imac.layout(n, l, lp)["n_G"]
    g = (w_f - RV64IMAC_SHOUT_ROUNDS) + rounds(d_s) - rounds(4) + dg + (L - RV64IMAC_RAM_L) + rounds(rv64m.ceil_log2(L)) - rounds(5)
    if program is not None:
        g += program[0]
    if ta is not None and ta[1] != 1:
        g += ta[0]
    return g - 6 - rounds(2) - rounds(3) - (12 + n)


def check_against_rv64imac(n, l, P, lp, w_f, L, program, ta, u_log_bits=None, l_g=None):
    """Site for site: the prover = RV64IMAC outside the changed sites; sigma_L and the grinding count by the closed forms.
    The Jolt side takes the real P and the general-row prefix l_g, the RV64IMAC side the effective P_e = P if l else 0
    and its full table (frontend_sites)."""
    old = rv64imac.frontend_sites(n, l, P=P if l else 0, lp=lp)
    new = frontend_sites(n, l, P, lp, w_f, L, program, ta, u_log_bits, l_g=l_g)
    proj, gamma, unfreshed = serial(new.sites, n, l, lp, w_f)
    keep = lambda s: not (s["stage"] in ("5.1 Spartan", "5.3 shift Router", "5.4 load Router", "shift/load Routers",
                                         "Shout tree", "7.4 program slot Mosaic", "7.4 trusted-advice slot Mosaic")
                          or (s["stage"] == "Trees A" and not s["role"].startswith("tree-merge")))
    a = [s for s in old.sites if keep(s)]
    b = [s for s in proj if keep(s)]
    assert len(a) == len(b), (n, l, P, lp, w_f)
    changed = set()
    for x, y in zip(a, b):
        if y is gamma:
            # The M lane's join: delta_M is received before DL-B's first gamma, which differs in freshness only.
            assert not x["fresh"] and y == dict(x, fresh=True), (n, l, P, lp, x, y)
        elif any(y is u for u in unfreshed):
            # The Trees M lane: nothing is absorbed on main between sigma_TM and register's first gamma, nor on the lane
            # before Trees M's first gamma (fresh after e_p with a pair table); each differs in freshness only.
            assert x["fresh"] and y == dict(x, fresh=False), (n, l, P, lp, x, y)
        elif x != y:
            assert (x["stage"], x["loss"], x["grind_bits"], x["fresh"], x["field"], x["kind"]) == \
                (y["stage"], y["loss"], y["grind_bits"], y["fresh"], y["field"], y["kind"]), (x, y)
            changed.add((x["stage"], x["role"]))
    allowed = {("5.2 Next", "mu (3)"), ("5.2 Next", "boundary bit points"), ("5.7 RAM Twist", "address rounds"),
               ("5.8 Shout", "address rounds"), ("7.2 Mosaic", "alpha")}
    allowed |= {(s["stage"], s["role"]) for s in old.sites if s["stage"] == "7.2 Mosaic"}
    assert changed <= allowed, (changed - allowed)
    # The M and BitZ sites are the RV64IMAC protocol's verbatim (ledger_rv64imac's profile-range check carries over),
    # but for Trees M's first gamma with a pair table, in freshness only (asserted above). The lanes' own sites are no
    # M sites.
    m_site = lambda s: ((s["stage"].startswith(("M", "DL-M", "Trees M", "IntMul")) or "BitZ" in s["stage"])  # noqa: E731
                        and (s["stage"], s["role"]) not in LANE_SITES)
    m_old = [s for s in old.sites if m_site(s)]
    m_new = [dict(s, fresh=True) if any(s is u for u in unfreshed) else s for s in proj if m_site(s)]
    assert m_old == m_new
    s_old, s_new = bitz.summary(old), bitz.summary(new)
    assert s_new["sigma_L"] - s_old["sigma_L"] == delta_closed_form(n, l, P, lp, w_f, L, program, ta, u_log_bits, l_g=l_g), \
        (n, l, P, lp, w_f, l_g, s_new["sigma_L"] - s_old["sigma_L"])
    assert s_new["sites_with_grinding"] - s_old["sites_with_grinding"] == \
        grinding_delta(n, l, lp, w_f, L, program, ta, u_log_bits, l_g=l_g), (n, l, P, lp, w_f, l_g)
    extra_runs = (max(0, rv64m.ceil_log2(shout_tree_d(w_f)) - 1) - 3     # tree layers l < d: sigma -> next gamma runs
                  + (rv64m.ceil_log2(L) - 1) - 4)
    if has_m_lane(l):
        # DL-B's gamma leaves DL-A's last kappa run; without the row merge delta_M joins DL-M2's last kappa run. The
        # Trees M lane: with a pair table sigma_TM and register's gamma make a run of two; without one DL-B's last kappa
        # run stays one of several (Trees M's gamma leaves it, sigma_TM and register's gamma join it).
        extra_runs += -1 + (not row_merge(n, l, lp)) + (lp != 0)
    # The CPU outer removes one multi-site run. The lockstep address trees have
    # two sigma/gamma runs in place of seven; the router coefficient adds one.
    assert s_new["multi_site_runs"] == s_old["multi_site_runs"] + extra_runs - 5, (n, w_f, s_new["multi_site_runs"])
    return s_new


def runs_ok(lg):
    return all(bitz.rv64m_site_ok(x) for x in lg.sites) and all(r["within_target"] for r in bitz.runs(lg))


# B5: the table's per-row column groups in the program part estimate (power-of-two widths): rom0 (W 0..127), rom1 (the W
# bits after rom0 up to mop: 37 with the narrowed pc4/target of B3 and the EEI's 7-bit register fields, padded to 64),
# rom3 (mop, 16) the Router selectors q_kind (8), q_ld (8), q_st (4), and effective wd (8): 236 bits per row. the inlines' new ROM fields
# change rom1's fill only while the bits after rom0 stay <= 64 + 16.
TABLE_GROUPS = (128, 64, 16, 8, 8, 4, 8)


def image_block(w, image_words):
    """J9.5: the aligned block [a0, a0 + 2^M) of window word indices that holds the image [2^w, 2^w + N)."""
    ram_w, n_ = 1 << w, image_words
    m = 0
    while ram_w >> m != (ram_w + n_ - 1) >> m:
        m += 1
    a0 = (ram_w >> m) << m
    assert a0 <= ram_w and ram_w + n_ <= a0 + (1 << m)
    assert m == (rv64m.ceil_log2(n_) if n_ <= ram_w else rv64m.ceil_log2(ram_w + n_)), (w, n_, m)
    return m, a0


def program_slot_bits(w_f, groups=TABLE_GROUPS, image_words=None, w=None):
    """J9.3: the program slot's variable count: the table's column groups (each 2^k bits per row, 2^w_f rows) and
    the image component Prog.img of 2^(M + 6) bits with M from J9.5's aligned block (w = log2 of
    the I/O block in words), placed by the rv64m.md M12 rule (sizes descending; powers of two pack without gaps)."""
    sizes = [g << w_f for g in groups]
    if image_words:
        m, _ = image_block(w, image_words)
        sizes.append(64 << m)
    sizes.sort(reverse=True)
    base = 0
    for s in sizes:
        base = -(-base // s) * s + s
    return rv64m.ceil_log2(base)


def slot_log_carriers(n_s, row_min=AKITA_ROW_MIN):
    """B11: a slot of 2^n_s bits opens on the smallest certified row with at least its carriers (zero padding)."""
    return max(n_s - SLOT_CHUNK_BITS, row_min)


_L_G_ENDPOINTS = {}


def l_g_endpoints(n, l, lp=0, w_pc=16, u_log_bits=None):
    """The general-row prefixes the grid enumerates at (n, l, l', w_pc, U): (l,) without an M table or at l <= L_G_MIN
    (below L_G_MIN only l_g = l is admitted), else (L_G_MIN, l). They cover every admitted l_g: the sites depend on l_g
    only through n_G (frontend_sites), the placement is gap-free so the used length grows with l_g, and the endpoint
    lengths differ by 320 (2^l - 2^L_G_MIN) bits, less than the 227 2^n + 96 2^l bits of the CPU, M.Q and M.T alone
    (l <= n), so they are within a factor of two and every intermediate n_G is an endpoint's (asserted, and each
    intermediate l_g checked directly). At l_g = l the layout is the full table's (asserted)."""
    key = (n, l, lp, w_pc, u_log_bits)
    if key not in _L_G_ENDPOINTS:
        full = layout(n, l, lp, w_pc, u_log_bits)
        assert layout(n, l, lp, w_pc, u_log_bits, l_g=l) == full, key
        if l <= L_G_MIN:
            _L_G_ENDPOINTS[key] = (l,)
        else:
            lo = layout(n, l, lp, w_pc, u_log_bits, l_g=L_G_MIN)
            assert lo["gap_bits"] == 0 and full["gap_bits"] == 0, key
            assert full["used_bits"] < 2 * lo["used_bits"] and full["n_G"] - lo["n_G"] <= 1, key
            for l_g in range(L_G_MIN + 1, l):
                assert layout(n, l, lp, w_pc, u_log_bits, l_g=l_g)["n_G"] in (lo["n_G"], full["n_G"]), (key, l_g)
            _L_G_ENDPOINTS[key] = (L_G_MIN, l)
    return _L_G_ENDPOINTS[key]


def check_grid():
    """Every site, squeeze run and physical address (physical_runs) within target on the program part grid (see the
    module docstring), each configuration with an M table at both general-row prefixes of l_g_endpoints. Returns counts,
    with the two pair-free Trees M addresses' worst rates (kappa_4's own, and the fork address of sigma_TM and
    register's gamma)."""
    classes = {}
    for P in range(1, FULL + 1):
        classes.setdefault(rv64m.opset_signature(P), []).append(P)
    assert len(classes) == 5
    reps = [0] + [m[0] for m in classes.values()]
    # Design C for every class whose sets contain MUL and MULHU (the M stage admits l' for every such P, and the
    # transcript depends on P only through its class): the first such mask of each class.
    pair = (1 << rv64m.OPS.index("MUL")) | (1 << rv64m.OPS.index("MULHU"))
    design_c = sorted(next(P for P in m if P & pair == pair) for m in classes.values() if any(P & pair == pair for P in m))
    assert design_c == [0x0009, 0x0029, 0x0049], [hex(P) for P in design_c]
    configs = runs = 0
    worst = -1e9
    physical = dict(addresses=0, worst=-1e9, pair_free=0, kappa_4=-1e9, fork=-1e9)
    fork_site = "%s: %s" % TREES_M_LANE_FORK

    def count(lg, l, lp, where):
        """Every census run and every physical address of lg within target, counted; and without a pair table the two
        addresses the Trees M fork label separates: kappa_4 alone, then sigma_TM with register's gamma."""
        nonlocal runs, worst
        census = bitz.runs(lg)
        for r in census:
            assert r["within_target"], where + (r["sites"][:2],)
            runs += 1
            if r["rate_log2"] is not None:
                worst = max(worst, r["rate_log2"])
        addresses = physical_runs(lg) if has_m_lane(l) else census
        for r in addresses:
            assert r["within_target"], where + ("physical address above 2^-128", r["sites"][:2])
            physical["addresses"] += 1
            if r["rate_log2"] is not None:
                physical["worst"] = max(physical["worst"], r["rate_log2"])
        if has_m_lane(l) and lp == 0:
            i = next(i for i, r in enumerate(addresses) if r["sites"][0] == fork_site)
            kappa_4, fork = addresses[i - 1], addresses[i]
            assert len(kappa_4["sites"]) == 1 and kappa_4["sites"][0].startswith("DL-B + M Router: kappa"), \
                where + (kappa_4["sites"],)
            assert len(fork["sites"]) == 2 and fork["sites"][1].startswith("5.6 register Twist: read/write batching gamma") \
                and fork["gate"] == 0, where + (fork["sites"],)
            physical["pair_free"] += 1
            physical["kappa_4"] = max(physical["kappa_4"], kappa_4["rate_log2"])
            physical["fork"] = max(physical["fork"], fork["rate_log2"])

    def one(n, l, P, lp, w_f, L, program, ta, u=None):
        """The configuration at each general-row prefix of l_g_endpoints; returns the full table's (l_g = l) sites."""
        nonlocal configs
        for l_g in l_g_endpoints(n, l, lp, w_f + 1, u):
            lg = frontend_sites(n, l, P, lp, w_f, L, program, ta, u, l_g=l_g)
            assert all(bitz.rv64m_site_ok(x) for x in lg.sites), (n, l, P, lp, w_f, l_g)
            count(lg, l, lp, (n, l, P, lp, w_f, l_g))
            configs += 1
        return lg

    def no_table(n, w_f, L, program, ta, u=None):
        """A run without an M table (l = l' = 0) for every class representative P != 0: P = 0's sites, site for site,
        at the same (n, w_f, L, slots, U) (the admission extension of J2.3 and J13.2)."""
        base = one(n, 0, 0, 0, w_f, L, program, ta, u)
        for P in reps[1:]:
            assert one(n, 0, P, 0, w_f, L, program, ta, u).sites == base.sites, (n, P, w_f, L)

    def slot_cases(w_f, full=True):
        """Per-slot Mosaics over the slots' logical sizes (J10.4): the program slot at n_P = w_f + 8 or
        w_f + 9 with 13 or 14 claims (11 or 12 Shout values + 2 image values), the trusted-advice slot at 2^22, 2^32 or
        2^6 bits (s_T = 8 bytes)."""
        out = [(None, None)] if w_f <= PUBLIC_W_F_MAX else []
        out += [((w_f + 8, 13), None), ((w_f + 9, 14), (22, 2))]
        if full:
            out.append(((w_f + 8, 13), (32, 2)))
            out.append(((w_f + 8, 14), (6, 2)))         # the smallest trusted advice: s_T = 8 bytes, n_T = 6 (J10.4)
        return out

    # (a) every w_f in [W_F_MIN, W_F_MAX], every slot case, every n, L in {17, 20, 32} (the ends of J14's range):
    #     P = 0 and the full set at l in {1, n - 5, n - 1} (the M stages are the RV64IMAC protocol's verbatim, asserted in (b)),
    #     and every class representative at l = 0 (no M table) equal to P = 0.
    for w_f in range(W_F_MIN, W_F_MAX + 1):
        for program, ta in slot_cases(w_f):
            for n in range(9, 33):
                for L in (17, 20, 32):
                    no_table(n, w_f, L, program, ta)
                    for l in sorted({1, max(1, n - 5), n - 1}):
                        one(n, l, FULL, 0, w_f, L, program, ta)
    # (b) every operation-set class and every l, and design C (every l in [L_MIN, n - 1], so every BitZ shape and both
    #     sides of the row merge l + 3 <= n, and every l') for every class with MUL and MULHU, at w_f in {15, 21, 29},
    #     with the RV64IMAC protocol's site-for-site check (which also asserts the M and BitZ sites verbatim); every
    #     class at l = 0 equal to P = 0, with and without U.
    for w_f in (15, 21, 29):
        for program, ta in slot_cases(w_f, full=False):
            for n in range(9, 33):
                check_against_rv64imac(n, 0, 0, 0, w_f, 24, program, ta)
                for u in (None, 25):
                    no_table(n, w_f, 24, program, ta, u)
                for P in reps[1:]:
                    check_against_rv64imac(n, 0, P, 0, w_f, 24, program, ta)
                for P in reps[1:]:
                    for l in range(1, n):
                        one(n, l, P, 0, w_f, 24, program, ta)
                        for l_g in l_g_endpoints(n, l, 0, w_f + 1):
                            check_against_rv64imac(n, l, P, 0, w_f, 24, program, ta, l_g=l_g)
                for P in design_c:
                    for l in range(rv64m.L_MIN, n):
                        for lp in range(rv64m.L_MIN, n + 1):
                            one(n, l, P, lp, w_f, 24, program, ta)
                            for l_g in l_g_endpoints(n, l, lp, w_f + 1):
                                check_against_rv64imac(n, l, P, lp, w_f, 24, program, ta, l_g=l_g)
    # (c) the EEI's sites (a_deltas, J6.5 and J8.4) on top: every n, w_f in {15, 21, 29}, (window log, L, U) in
    #     {(1, 24, 2^25 bits), (4, 17, none), (12, 32, 2^16 bits)}, P = 0 and the full set at l in {1, n - 5, n - 1};
    #     and design C: the full set at l = max(L_MIN, n - 5) with l' in {L_MIN, n} (n > L_MIN).
    reg_configs = 0
    for w_f in (15, 21, 29):
        for program, ta in slot_cases(w_f, full=False):
            if program is not None:
                program = (program[0], program[1] + PROGRAM_REGISTER_LEAVES)
            for c, L, u in ((1, 24, 25), (4, 17, None), (12, 32, 16)):
                reg = dict(A_REGISTRY, final_ram_window_log=c)
                for n in range(9, 33):
                    cases = [(0, 0, 0)] + [(0, P, 0) for P in reps[1:]] + [(l, FULL, 0) for l in sorted({1, max(1, n - 5), n - 1})]
                    if n > rv64m.L_MIN:
                        cases += [(max(rv64m.L_MIN, n - 5), FULL, lp) for lp in sorted({rv64m.L_MIN, n})]
                    for l, P, lp in cases:
                        for l_g in l_g_endpoints(n, l, lp, w_f + 1, u):
                            lg = frontend_sites(n, l, P, lp, w_f, L, program, ta, u_log_bits=u, registry=reg, l_g=l_g)
                            base = frontend_sites(n, l, P, lp, w_f, L, program, ta, u_log_bits=u, l_g=l_g)
                            count(lg, l, lp, (n, l, l_g, w_f, c))
                            sa, sb = bitz.summary(lg), bitz.summary(base)
                            assert sa["sigma_L"] - sb["sigma_L"] == a_closed_form(n, reg, w_f, program is not None), (n, l, l_g, w_f, c)
                            if l == 0:
                                # no M table: P = 0's sites with the registry on, at the same window, slots and U
                                assert lg.sites == frontend_sites(n, 0, 0, 0, w_f, L, program, ta, u_log_bits=u, registry=reg).sites
                            assert sa["multi_site_runs"] == sb["multi_site_runs"] - 1 + 2 * (program is not None)
                            configs += 1
                            reg_configs += 1
    return dict(configurations=configs, runs_checked=runs, worst_run_rate_log2=worst, registry_configurations=reg_configs,
                physical_addresses_checked=physical["addresses"], worst_physical_address_rate_log2=physical["worst"],
                trees_m_fork_without_pair_table=dict(configurations=physical["pair_free"],
                                                     kappa_4_rate_log2=physical["kappa_4"],
                                                     fork_address_rate_log2=physical["fork"]))


def check_l_eq_n():
    """l = n (more than T/2 M cycles at the same n, rv64m.md M4) on the Jolt layout (J10.2). Without U or a pair table
    G has n_G = n + 9 at l_g = L_G_MIN (N = 2^(n+2)) and n_G = n + 10 at l_g = l (N = 2^(n+3)); at every point of the
    grid below n_G is at most that of the same tables at n + 1. For n = 9..32 and w_f in {15, 21, 29} with check_grid's
    (b) slot cases, every operation-set class and, for the classes with MUL and MULHU, every l' in L_MIN..n, each at
    both general-row prefixes of l_g_endpoints: every site, squeeze run and physical address within target, and the
    site-for-site comparison with the RV64IMAC protocol at l = n (check_against_rv64imac, with its closed forms at the
    prover's n_G); and with the EEI registry (check_grid's (c) windows, L and U) for the full set at l' in {0, L_MIN,
    n}. Returns (configurations, runs and physical addresses checked, worst rate log2)."""
    classes = {}
    for P in range(1, FULL + 1):
        classes.setdefault(rv64m.opset_signature(P), []).append(P)
    reps = [m[0] for m in classes.values()]
    pair = (1 << rv64m.OPS.index("MUL")) | (1 << rv64m.OPS.index("MULHU"))
    design_c = sorted(next(P for P in m if P & pair == pair) for m in classes.values() if any(P & pair == pair for P in m))
    configs = checked = 0
    worst = -1e9

    def count(lg, where):
        nonlocal configs, checked, worst
        assert all(bitz.rv64m_site_ok(x) for x in lg.sites), where
        for r in bitz.runs(lg) + physical_runs(lg):
            assert r["within_target"], where + (r["sites"][:2],)
            checked += 1
            if r["rate_log2"] is not None:
                worst = max(worst, r["rate_log2"])
        configs += 1

    for n in range(9, 33):
        for w_f in (15, 21, 29):
            lo = layout(n, n, 0, w_f + 1, l_g=L_G_MIN)
            hi = layout(n, n, 0, w_f + 1, l_g=n)
            assert (lo["n_G"], hi["n_G"]) == (n + 9, n + 10), (n, w_f)
            for program, ta in ([(None, None)] if w_f <= PUBLIC_W_F_MAX else []) + [((w_f + 8, 13), None),
                                                                                    ((w_f + 9, 14), (22, 2))]:
                for P, lp in [(P, 0) for P in reps] + [(P, lp) for P in design_c for lp in range(rv64m.L_MIN, n + 1)]:
                    for l_g in l_g_endpoints(n, n, lp, w_f + 1):
                        assert layout(n, n, lp, w_f + 1, l_g=l_g)["n_G"] <= layout(n + 1, n, lp, w_f + 1, l_g=l_g)["n_G"]
                        lg = frontend_sites(n, n, P, lp, w_f, 24, program, ta, l_g=l_g)
                        count(lg, (n, P, lp, w_f, l_g))
                        check_against_rv64imac(n, n, P, lp, w_f, 24, program, ta, l_g=l_g)
            program, ta = (w_f + 8, 13 + PROGRAM_REGISTER_LEAVES), None
            for c, L, u in ((1, 24, 25), (4, 17, None), (12, 32, 16)):
                reg = dict(A_REGISTRY, final_ram_window_log=c)
                for lp in sorted({0, rv64m.L_MIN, n}):
                    for l_g in l_g_endpoints(n, n, lp, w_f + 1, u):
                        lg = frontend_sites(n, n, FULL, lp, w_f, L, program, ta, u_log_bits=u, registry=reg, l_g=l_g)
                        base = frontend_sites(n, n, FULL, lp, w_f, L, program, ta, u_log_bits=u, l_g=l_g)
                        count(lg, (n, lp, w_f, l_g, c))
                        assert bitz.summary(lg)["sigma_L"] - bitz.summary(base)["sigma_L"] == \
                            a_closed_form(n, reg, w_f, True), (n, lp, w_f, l_g, c)
    return dict(configurations=configs, runs_checked=checked, worst_run_rate_log2=worst)


def check_rv64imac_shape():
    """Check the public RV64IMAC-sized program with both general-prefix endpoints.
    The independent closed form prices each replaced family and both layouts."""
    for n in range(9, 33):
        for l in range(n):
            P = FULL if l else 0
            for l_g in l_g_endpoints(n, l):
                check_against_rv64imac(n, l, P, 0, 15, RV64IMAC_RAM_L, None, None, l_g=l_g)
            old = bitz.summary(rv64imac.frontend_sites(n, l, P=P))["sigma_L"]
            delta = delta_closed_form(n, l, P, 0, 15, RV64IMAC_RAM_L, None, None)
            for v in (1, 4, 12):
                reg = dict(A_REGISTRY, final_ram_window_log=v)
                full = frontend_sites(n, l, P, 0, 15, registry=reg)
                assert bitz.summary(full)["sigma_L"] == old + delta + a_closed_form(n, reg), (n, l, v)


def pcs_rows():
    """The certified Akita rows (ledger_rv64imac_large's merge of the three evidence sets)."""
    pcs = json.load(open(os.path.join(HERE, "pcs_sites_base.json")))["per_log_carriers"]
    large = json.load(open(os.path.join(HERE, "large-rows", "pcs_sites_large.json")))["per_log_carriers"]
    large.update(json.load(open(os.path.join(HERE, "block-rows", "pcs_sites_block.json")))["per_log_carriers"])
    for log, v in large.items():
        if log in pcs:
            assert (pcs[log]["interactive_error_num"], pcs[log]["interactive_error_den"]) == \
                (v["interactive_error_num"], v["interactive_error_den"]), log
        pcs.setdefault(log, v)
    cert = json.load(open(os.path.join(HERE, "certified-rows.json")))["rows"]
    logs = sorted(r["log_carriers"] for r in cert)
    assert logs == list(range(AKITA_ROW_MIN, logs[-1] + 1)) and all(str(x) in pcs for x in logs)
    return {int(k): v for k, v in pcs.items() if int(k) in logs}


# The PCS backends' certified rows (J10.5): Akita's certified rows, and the site exports of WHIR and
# flock imported under backends/ (README there: provenance and sha256). A row is usable for a slot iff it is in
# the backend's table; every site of every imported row is re-checked here (rate recomputed from loss or error, set
# and grinding), and every squeeze run, for a per-proof slot and for a precommitted
# one (WHIR's precommitment OOD: sites.rs slot_sites, the commitment OOD's loss comb2(l0) mu0 with the point from the
# root; flock's exported precommitted rows).
BACKENDS = {
    "whir-r2": ("backends/whir/j7w_sites_r2-k6-d4-f4-pow16-b129.json", "whir"),
    "whir-r4": ("backends/whir/j7w_sites_r4-k6-d4-f4-pow16-b129.json", "whir"),
    "flock-slim": ("backends/flock/flock-slim.json", "flock"),
    "flock-fast": ("backends/flock/flock-fast.json", "flock"),
    "flock-ud": ("backends/flock/flock-ud.json", "flock"),
}

# WHIR's per-role parameter set R (J10.3, J10.4): the precommitted slots (Program, TrustedAdvice) are committed and
# opened at rate 1/16 and every per-proof slot at rate 1/4, each slot alone, in layout order, by the per-slot protocol.
# So R's table is the rate-1/16 export's precommitted rows with the rate-1/4 export's trace rows, and a layout's sites are
# its slots' rows side by side: R adds no site and no challenge. A layout with a precommitted slot binds protocol_R; a
# layout with none ([G]) is whir-r2's, under WHIR's protocol_identity() (params.rs; its hex is pinned in tests.rs).
WHIR_R = dict(precommitted="whir-r4", trace="whir-r2")
WHIR_R_TAG = b"magnetar/pcs/binary-whir/protocol-r"
WHIR_R_RULE = (b"per-role profiles after J10.1 validation: Program (Preprocessed) and TrustedAdvice (Trusted) slots "
               b"at r4-k6-d4-f4-pow16-b129 (rate 1/16), every per-proof slot at r2-k6-d4-f4-pow16-b129 (rate 1/4); "
               b"each slot opened alone in layout order; a layout with no precommitted slot runs under the base "
               b"protocol digest")
WHIR_PROTOCOL_IDENTITY = "dbe34005c2167a3f204781f38447e418c773b0db8fd22b825b6088f8017731e6"
WHIR_R_PROTOCOL = "af259b23a7c837f9ee43b1b9eca840294bb57c6e6b729b006cdbc476de82417d"
# R's layouts: the precommitted slots on their smallest row (2^15 carriers) with the trace on 2^(n+1) carriers, n = 24..27.
WHIR_R_LOGS = dict(program=15, trusted_advice=15)
WHIR_R_TRACE_LOGS = (25, 26, 27, 28)
# The figures the specification and the design notes quote (n = 27: [P 2^15, T 2^15, G 2^28]), asserted below.
WHIR_R_QUOTED = {("program", "trusted_advice", "trace", 28): (94, -126.21990, -110.65626, -129.17715),
                 ("program", "trace", 28): (71, -126.54715, None, None),
                 ("trace", 28): (48, -126.97109, None, None)}


# WHIR's first site of a row (sites.rs slot_sites): a per-proof slot's commitment OOD (the export's), and the role and
# reference a precommitted slot has instead (REF_OOD0, REF_PRE). One fixture holds both; the backend's test
# (per_role_sites_match_the_imported_exports_field_by_field) checks the live sites against the same file.
WHIR_FIRST_SITES_PATH = "backends/whir/whir-r-first-sites.json"
WHIR_FIRST_SITE = json.load(open(os.path.join(HERE, WHIR_FIRST_SITES_PATH), encoding="utf-8"))
WHIR_OOD_ROLE = WHIR_FIRST_SITE["per_proof"]["role"]
WHIR_OOD_REF = WHIR_FIRST_SITE["per_proof"]["reference"]
WHIR_PRE_ROLE = WHIR_FIRST_SITE["precommitted"]["role"]
WHIR_PRE_REF = WHIR_FIRST_SITE["precommitted"]["reference"]


def digest_framed(tag, parts):
    """SHA3-256 over u64_le(len x) || x for x in [tag] ++ parts (the specification's digest_framed)."""
    h = hashlib.sha3_256()
    for x in [tag] + list(parts):
        h.update(len(x).to_bytes(8, "little"))
        h.update(x)
    return h.digest()


def site_error_log2(x):
    """The site's single-copy error (before grinding); -inf for a site of loss 0 (flock's L0 point z0 in the
    transport's run: no bad event once F1 or W-C1 binds the commitment; docs/flock-backend.md)."""
    if "loss" in x:
        return -math.inf if x["loss"] == 0 else math.log2(x["loss"]) - x["card_log2"]
    return x["error_log2"]


def site_rate_log2(x):
    """Per-query rate of an exported site, recomputed: its error (log2(loss) - set, or error_log2) minus grinding."""
    return site_error_log2(x) - x["grind_bits"]


def row_runs(row):
    """The squeeze runs of an imported row (J10.5): (membership, [(label, multiplicity,
    rate_log2, excess_bits)]).

    Exported membership (flock's schema, e2e_bench --pcs-sites): every site has "runs", the run
    index of each of its `multiplicity` rounds, and the row has "run_grind_bits", each run's PoW. A run's rate is the
    sum of the errors of the site rounds in it over 2^(its PoW); a site's grind_bits is the least of its runs' PoWs.
    Without it, the grind-headed joint bound, from the export alone: a proof of work absorbs its
    nonce (spongefish; flock's schedule.rs every_grind_has_bits), so every round of a grinding site starts a run and two
    grinding sites never share one, while a non-grinding site may share any run. Each grinding round's run is then at
    most its own error plus E_0, the errors of every non-grinding site of the row with multiplicity, over 2^grind, and
    a run of non-grinding sites alone at most E_0 over 1. This uses no order and holds for every placement of the
    non-grinding sites; excess_bits is what E_0 adds to the grinding round's own rate."""
    sites = row["sites"]
    if "run_grind_bits" in row:
        gates = row["run_grind_bits"]
        terms = [[] for _ in gates]
        for x in sites:
            assert len(x["runs"]) == x["multiplicity"], (x["role"], x["runs"])
            assert x["grind_bits"] == min(gates[r] for r in x["runs"]), (x["role"], x["runs"])
            for r in x["runs"]:
                terms[r].append(x)
        assert all(terms), "a run without a site"
        out = []
        for r, xs in enumerate(terms):
            e = math.fsum(2.0 ** site_error_log2(x) for x in xs)
            if e > 0:
                out.append((f"run {r}: " + " + ".join(x["role"] for x in xs), 1, math.log2(e) - gates[r], 0.0))
        return "exported", out
    assert not any("runs" in x for x in sites), "site runs without run_grind_bits"
    e0 = math.fsum(x["multiplicity"] * 2.0 ** site_error_log2(x) for x in sites if x["grind_bits"] == 0)
    out = []
    for x in sites:
        if x["grind_bits"] > 0 and site_error_log2(x) > -math.inf:   # a loss-0 round's run is within the joint one
            e = 2.0 ** site_error_log2(x)
            out.append((x["role"], x["multiplicity"], math.log2(e + e0) - x["grind_bits"],
                        math.log1p(e0 / e) / math.log(2)))
    if e0 > 0:
        out.append(("non-grinding sites, joint", 1, math.log2(e0), 0.0))
    return "grind-headed bound", out


def check_rows(rows):
    """Every site of every row at most 2^-128 per query (recomputed, and equal to the export's rate); the row's
    interactive error (sum over sites and multiplicities, before grinding) equal to the export's; every squeeze run
    (row_runs) at most 2^-128 per query (the target) and at most 2^-129 (the hash backends' derive rule; float
    tolerance 1e-9 bits, the bound's excess recorded exactly). Returns {log: dict(interactive_error_log2,
    min_margin_bits (per site), min_run_margin_bits, max_bound_excess_bits, membership, weakest_run, site_count,
    run_count)}."""
    out = {}
    for log, row in rows.items():
        worst, err = -1e9, 0.0
        for x in row["sites"]:
            r = site_rate_log2(x)
            if r == -math.inf:
                assert x["rate_log2"] is None, (log, x["role"])
                continue
            assert abs(r - x["rate_log2"]) < 1e-9, (log, x["role"], r, x["rate_log2"])
            assert r <= -128 + 1e-12 and x["meets_target"], (log, x["role"], r)
            worst = max(worst, r)
            err += x["multiplicity"] * 2.0 ** site_error_log2(x)
        assert abs(math.log2(err) - row["interactive_error_log2"]) < 1e-6, (log, math.log2(err), row["interactive_error_log2"])
        membership, runs = row_runs(row)
        weakest = max(runs, key=lambda r_: r_[2])
        assert weakest[2] <= -128 + 1e-12, (log, weakest)
        assert weakest[2] <= -129 + 1e-9, (log, weakest, "derive@129")
        out[log] = dict(interactive_error_log2=math.log2(err), min_margin_bits=-128 - worst, site_count=len(row["sites"]),
                        min_run_margin_bits=-128 - weakest[2], weakest_run=weakest[0], run_count=len(runs),
                        max_bound_excess_bits=max(r_[3] for r_ in runs), membership=membership)
    return out


def load_backends():
    """{profile: {"trace": {log: summary}, "precommitted": {log: summary}}}, every row checked."""
    tables = {}
    for name, (path, kind) in BACKENDS.items():
        d = json.load(open(os.path.join(HERE, path)))
        if kind == "whir":
            rows = {int(k[3:]): v for k, v in d["rows"].items()}
            pre = {}
            for log, row in rows.items():
                first = row["sites"][0]
                assert first["role"] == WHIR_OOD_ROLE and first["reference"] == WHIR_OOD_REF and first["level"] == 0, (name, log)
                # sites.rs slot_sites(g, precommitted = true): the same loss, set, multiplicity and grinding, with the
                # precommitment's role and reference (the point from the root, W-C1).
                pre[log] = dict(row, sites=[dict(first, role=WHIR_PRE_ROLE, reference=WHIR_PRE_REF)] + row["sites"][1:])
                head = pre[log]["sites"][0]
                assert {k: head[k] for k in ("role", "reference")} == WHIR_FIRST_SITE["precommitted"], (name, log)
        else:
            assert d["backend"] == "flock" and d["profile"] == name, (name, d["profile"])
            rows = {int(k): v for k, v in d["per_log_carriers"].items()}
            pre = {int(k): v for k, v in d["precommitted_per_log_carriers"].items()}
            for log, row in pre.items():
                if name == "flock-ud":      # P-UD: unique decoding (list <= 1) binds a precommitment as it is (J10.3)
                    assert row == rows[log], (name, log)
                else:                       # slim, fast: W-C1 option (a), one binding site <= 2^-235.8 per RO query
                    assert row["sites"][0]["role"].startswith("precommitment binding"), (name, log)
                    assert row["sites"][0]["rate_log2"] <= -235.8 + 1e-9, (name, log, row["sites"][0]["rate_log2"])
        tables[name] = dict(trace=check_rows(rows), precommitted=check_rows(pre), raw=dict(trace=rows, precommitted=pre))
        assert sorted(tables[name]["trace"]) == sorted(tables[name]["precommitted"]), name
    # R: no new row, each slot's row from its role's export (both exports certify 2^15 ... 2^32).
    r = dict(trace=WHIR_R["trace"], precommitted=WHIR_R["precommitted"])
    tables["whir-R"] = {kind: tables[b][kind] for kind, b in r.items()}
    tables["whir-R"]["raw"] = {kind: tables[b]["raw"][kind] for kind, b in r.items()}
    assert sorted(tables["whir-R"]["trace"]) == sorted(tables["whir-R"]["precommitted"])
    order = list(BACKENDS)
    order.insert(order.index(WHIR_R["precommitted"]) + 1, "whir-R")
    return {name: tables[name] for name in order}


def whir_r(tables):
    """R's identity (its two exports and its protocol digest, recomputed from WHIR's protocol_identity() and the rule)
    and its layouts: per layout, the site count, the union with grinding (the sum of every site's per-query rate, with
    multiplicity), the interactive sum (the sum of the errors before grinding) and the weakest squeeze run. Each slot
    is opened alone and its opening starts with a prover message, so no squeeze run spans two slots and the layout's
    weakest run is its rows' (row_runs)."""
    protocol = digest_framed(WHIR_R_TAG, [bytes.fromhex(WHIR_PROTOCOL_IDENTITY), WHIR_R_RULE]).hex()
    assert protocol == WHIR_R_PROTOCOL, protocol
    raw = tables["whir-R"]["raw"]
    layouts = []
    for log_g in WHIR_R_TRACE_LOGS:
        for slots in (("program", "trusted_advice", "trace"), ("program", "trace"), ("trusted_advice", "trace"), ("trace",)):
            rows = [raw["trace"][log_g] if slot == "trace" else raw["precommitted"][WHIR_R_LOGS[slot]] for slot in slots]
            sites = [x for row in rows for x in row["sites"] if site_error_log2(x) > -math.inf]
            union = math.log2(math.fsum(x["multiplicity"] * 2.0 ** site_rate_log2(x) for x in sites))
            interactive = math.log2(math.fsum(x["multiplicity"] * 2.0 ** site_error_log2(x) for x in sites))
            weakest = max((run for row in rows for run in row_runs(row)[1]), key=lambda r_: r_[2])
            assert all(site_rate_log2(x) <= -128 + 1e-12 for x in sites) and weakest[2] <= -129 + 1e-9
            e = dict(slots=list(slots), log_carriers={slot: (log_g if slot == "trace" else WHIR_R_LOGS[slot]) for slot in slots},
                     profiles={slot: WHIR_R["trace" if slot == "trace" else "precommitted"] for slot in slots},
                     protocol=protocol if len(slots) > 1 else WHIR_PROTOCOL_IDENTITY,
                     site_count=sum(len(row["sites"]) for row in rows), union_log2=union, interactive_log2=interactive,
                     weakest_run_log2=weakest[2], weakest_run=weakest[0])
            quoted = WHIR_R_QUOTED.get(tuple(slots) + (log_g,))
            if quoted:
                count, u, i, w = quoted
                assert e["site_count"] == count and round(union, 5) == u, (slots, log_g, e)
                assert i is None or round(interactive, 5) == i, (slots, log_g, interactive)
                assert w is None or round(weakest[2], 5) == w, (slots, log_g, weakest)
            if slots == ("trace",):     # [G] under R is whir-r2's row, under today's digest
                assert rows[0] is tables["whir-r2"]["raw"]["trace"][log_g]
            layouts.append(e)
    first_sites = dict(path=WHIR_FIRST_SITES_PATH,
                       sha256=hashlib.sha256(open(os.path.join(HERE, WHIR_FIRST_SITES_PATH), "rb").read()).hexdigest())
    return dict(tables=WHIR_R, first_sites=first_sites, rule=WHIR_R_RULE.decode(), protocol_tag=WHIR_R_TAG.decode(),
                protocol_identity=WHIR_PROTOCOL_IDENTITY, protocol_R=protocol, layouts=layouts)


def backend_rows(pcs, tables):
    """Per backend profile: {"min", "max", "trace", "precommitted"} log-carrier rows (Akita: the certified rows for both)."""
    out = {"akita": dict(trace={k: dict(interactive_error_log2=v["interactive_error_log2"]) for k, v in pcs.items()})}
    out["akita"]["precommitted"] = out["akita"]["trace"]
    out.update(tables)
    for v in out.values():
        logs = sorted(v["trace"])
        assert logs == list(range(logs[0], logs[-1] + 1)), logs
        v["min"], v["max"] = logs[0], logs[-1]
    return out


def slot_row(rows, n_s):
    """J10.5: the row a slot of 2^n_s bits opens on, or None (NotAdmitted) when its raised size has no row."""
    c = max(n_s - SLOT_CHUNK_BITS, rows["min"])
    return c if c <= rows["max"] else None


# Configurations the spec quotes (B8, B10, B11): two parameter points, w_f = 21 (2^21 halfword rows), w_pc = 22,
# D.pc_hi = 8, trusted advice 2^22 and 2^26 bits.
FIXTURE_SHAPES = {
    "point1": dict(w_f=21, L=24, ta_bits=22, w=22, image_words=(2_590_000 + 7) // 8),     # I/O block 2^22 words (J5.3)
    "point2": dict(w_f=21, L=28, ta_bits=26, w=23, image_words=(2_400_000 + 7) // 8),   # I/O block 2^23 words
}
ROM_CLAIMS = {0: 11, FULL: 12}        # Ordinary decoded fields: the RV64IMAC protocol's 11 / 12, minus rom2's claim (no rom2 block, J9.1),
                                        # plus the boundary's halt_ok claim (J5.7): the same counts
PROGRAM_REGISTER_LEAVES = 3 * 7
IMAGE_CLAIMS = 2                        # J3-A: RAM Twist's M0 image claims (two value points); to be confirmed
FIXTURE_WINDOW_LOG = 1                  # J6.4: model both census fixtures with a two-word output block


def mosaic_cpu_list(L, w_f, u_present):
    """J13.3's Mosaic list of Jolt without M operations, as ordered claim identifiers (production order; README 7.2
    as amended by rv64imac.md C6, J9.1's z layout and tie rule, J5.7's boundary, J6.5's RAM Twist, J7.2's U)."""
    h = w_hi(w_f + 1)
    z = ["D.rest0", "D.pc", "D.rest1", "D.rest2", "D.rest3"]
    if h:                                                 # D.pc_hi at its ascending z base (J9.1 tie rule)
        after = {16: "D.rest1", 8: "D.rest1", 4: "D.rest1", 2: "D.rest2"}.get(h, "D.rest3")
        z.insert(z.index(after) + 1, "D.pc_hi")
    hi = ["D.pc_hi"] if h else []
    out = [f"Spartan Z_b {b} (stage 3)" for b in z]
    out += [f"Next {b}(r')" for b in ["D.pc"] + hi]
    out += [f"boundary {b}(0)" for b in ["D.pc"] + hi]
    out += ["store Inc_ram(nu_o || nu_t)", "store memory_access(r'_t)"]
    if u_present:
        out += ["RAM Twist U(rho1_o || r_k[0..d_U-3))", "RAM Twist U(rho2_o || r_k[0..d_U-3))"]
    out += ["RAM Twist Inc_ram(rho1_o || r')", "RAM Twist Inc_ram(rho2_o || r')", "RAM Twist Inc_ram(r_o || r_t)"]
    out += [f"Trees A shared offset bit {i}" for i in range(3)]
    out += [f"DL-A carry[{i}]" for i in range(3, 3 + L)] + ["DL-A memory_access"]
    out += ["register Twist Inc_reg(r_y[0..6) || r_t)"] + \
           [f"register Twist Inc_reg({q} || r')" for q in ("r_y[0..6)", "xi_0..5", "kappa_6")]
    out += [f"DL-C {c}" for c in ("static_trap", "mem_fault", "we")]
    out += [f"Shout tree pc bit {i} ({'D.pc' if i < 16 else 'D.pc_hi'})" for i in range(1, w_f + 1)]
    assert len(out) == mosaic_cpu(L, w_f, h, u_present), (len(out), L, w_f, h)
    return out


def shout_list(P):
    """J13.3's Shout gamma list of Jolt (production order), as (identifier, ROM group)."""
    out = [("Spartan rom0 (stage 3)", "rom0"), ("Spartan rom1 (stage 3)", "rom1"), ("Spartan rom3 (stage 3)", "rom3"),
           ("boundary exit kind at T-1 (stage 4)", "rom0"), ("shift Router Q_kind (stage 5)", "q_kind"),
           ("load Router Q_ld (stage 5)", "q_ld"), ("store Router Q_st (stage 9)", "q_st"),
           ("DL-A rom0 (stage 12)", "rom0"), ("DL-B rom0 (stage 13)", "rom0")]
    if P:
        out.append(("M Router rom3 (stage 13, inside DL-B)", "rom3"))
    out += [("DL-C rom0 (stage 16)", "rom0"), ("DL-C rom3 (stage 16)", "rom3")]
    assert len(out) == ROM_CLAIMS[FULL if P else 0]
    return out


def claim_lists(name):
    """The normative ordered claim lists of J13.3 (J4.4: the data is normative, J13.3's prose is commentary) at a
    fixture shape: Mosaic's CPU part (without M operations; with M operations the RV64IMAC protocol's M and design C claims join at
    their places), DL-A's and DL-C's gamma, Shout's gamma, and the two slots' lists, for P = 0 and the full set."""
    f = FIXTURE_SHAPES[name]
    L = f["L"]
    dl_a = ["Spartan ramaddr Z_b (stage 3)"]
    dl_a += [f"Trees A ramaddr leaf bit {i} (stage 11)" for i in range(L)]
    dl_c = [f"Spartan {b} Z_b" for b in ("mode_guard", "ra1", "ra2", "wa", "static_cause")]
    assert len(dl_a) == 1 + L + A_REGISTRY["dl_a_extra"] and len(dl_c) == A_REGISTRY["dl_c_claims"]
    out = dict(shape=name, w_f=f["w_f"], L=L, w_hi=w_hi(f["w_f"] + 1),
               mosaic_cpu_without_U=mosaic_cpu_list(L, f["w_f"], False),
               mosaic_cpu_with_U=mosaic_cpu_list(L, f["w_f"], True), dl_a=dl_a, dl_c=dl_c,
               trusted_advice_slot=["T(rho1_o || r_k[0..alpha_T)) (stage 10)", "T(rho2_o || r_k[0..alpha_T)) (stage 10)"])
    for tag, P in (("P0", 0), ("Pfull", FULL)):
        sh = shout_list(P)
        out[f"shout_{tag}"] = [c for c, _ in sh]
        out[f"shout_{tag}"][-2:-2] = [f"register Twist {port} selector at {point}" for port, point in
                                      (("ra1", "read/write"), ("ra2", "read/write"), ("wa", "read/write"), ("wa", "value"))]
        # V_i numbers Shout's batch, the four register selectors included: DL-C's two claims follow them (J13.3).
        out[f"program_slot_{tag}"] = ["Prog.img(rho1_o || r_k[0:M]) (stage 10)", "Prog.img(rho2_o || r_k[0:M]) (stage 10)"] + \
            [f"Prog.{g}(eta_{k} || r_k) = V_{k}: {c} (stage 17)" for i, (c, g) in enumerate(sh) for k in [i + 1 + 4 * (i >= len(sh) - 2)]]
        out[f"program_slot_{tag}"] += [f"Shout program {port} bit {i}" for port in ("ra1", "ra2", "wa") for i in range(7)]
        assert len(out[f"program_slot_{tag}"]) == ROM_CLAIMS[P] + IMAGE_CLAIMS + PROGRAM_REGISTER_LEAVES
    return out


def check_claim_lists(lists, registry):
    """The lists' lengths are the ledger's element counts at the fixture shape (P = 0 and the full set, with and
    without U), site by site: Mosaic's alpha (P = 0), DL-A's and DL-C's gamma, Shout's gamma, the slots' alpha."""
    name = lists["shape"]
    f = FIXTURE_SHAPES[name]
    n_p = program_slot_bits(f["w_f"], image_words=f["image_words"], w=f["w"])
    for tag, P in (("P0", 0), ("Pfull", FULL)):
        for u in (None, 16):
            n, l = 24, (0 if P == 0 else 18)
            lg = frontend_sites(n, l, P, 0, f["w_f"], f["L"], (n_p, ROM_CLAIMS[P] + IMAGE_CLAIMS + PROGRAM_REGISTER_LEAVES), (f["ta_bits"], 2),
                                u_log_bits=u, registry=registry)
            el = {}
            for x in lg.sites:
                el.setdefault((x["stage"], x["role"].split(" (")[0]), x["elements"])
            assert el[("5.8 Shout", "gamma")] == len(lists[f"shout_{tag}"]), (name, tag)
            assert el[("DL-A broadcast", "gamma")] == len(lists["dl_a"]), (name, tag)
            assert el[("DL-C broadcast", "gamma")] == len(lists["dl_c"]), (name, tag)
            assert el[("7.4 program slot Mosaic", "alpha")] == len(lists[f"program_slot_{tag}"]), (name, tag)
            assert el[("7.4 trusted-advice slot Mosaic", "alpha")] == len(lists["trusted_advice_slot"]), (name, tag)
            if P == 0:
                key = "mosaic_cpu_with_U" if u else "mosaic_cpu_without_U"
                assert el[("7.2 Mosaic", "alpha")] == len(lists[key]), (name, u, el[("7.2 Mosaic", "alpha")])


def shape_entry(name, n, l, P, pcs, lp=0, u_log_bits=None, registry=None, backends=None, L=None, l_g=None):
    """One fixture configuration with its PCS slot rows; l_g None is the full table (l_g = l, the largest G)."""
    f = FIXTURE_SHAPES[name]
    L = f["L"] if L is None else L    # the fixture's RAM size unless a run used another (the backends table)
    n_p = program_slot_bits(f["w_f"], image_words=f["image_words"], w=f["w"])
    n_p_akita = slot_log_carriers(n_p) + SLOT_CHUNK_BITS
    n_t_akita = slot_log_carriers(f["ta_bits"]) + SLOT_CHUNK_BITS
    # J10.4: the per-slot Mosaics run over the logical sizes; only the PCS claims are raised.
    p_e = P if l else 0           # the effective operation set (frontend_sites): no M table, P = 0's sites
    program = (n_p, ROM_CLAIMS[FULL if p_e else 0] + IMAGE_CLAIMS + (PROGRAM_REGISTER_LEAVES if registry else 0))
    ta = (f["ta_bits"], 2)
    lg = frontend_sites(n, l, P, lp, f["w_f"], L, program, ta, u_log_bits, registry=registry, l_g=l_g)
    s = bitz.summary(lg)
    assert s["all_runs_within_target"]
    lay = layout(n, l, lp, f["w_f"] + 1, u_log_bits, l_g=l_g)
    # the trace's PCS row is its raised row (J10.5), as the other slots'; Mosaic stays logical.
    slots = dict(trace=slot_log_carriers(lay["n_G"]), program=n_p_akita - 7, trusted_advice=n_t_akita - 7)
    comb = 2.0 ** s["interactive_error_log2"]
    pcs_terms = {}
    for slot, log in slots.items():
        p = pcs[log]
        pcs_terms[slot] = dict(log_carriers=log, interactive_error_log2=p["interactive_error_log2"])
        comb += p["interactive_error_num"] / p["interactive_error_den"]
    old = bitz.summary(rv64imac.frontend_sites(n, l, P=p_e, lp=lp))
    # Every backend (J10.4, J10.5): one opening per slot on the slot's raised row; NotAdmitted if a slot has no row.
    per_backend = {}
    for b, rows in (backends or {}).items():
        slot_logs = dict(trace=slot_row(rows, lay["n_G"]), program=slot_row(rows, n_p),
                         trusted_advice=slot_row(rows, f["ta_bits"]))
        if any(v_ is None for v_ in slot_logs.values()):
            per_backend[b] = dict(admitted=False, rows=slot_logs)
            continue
        tot = 2.0 ** s["interactive_error_log2"]
        for slot, log in slot_logs.items():
            table = rows["trace"] if slot == "trace" else rows["precommitted"]
            tot += 2.0 ** table[log]["interactive_error_log2"]
        per_backend[b] = dict(admitted=True, rows=slot_logs, combined_interactive_log2=math.log2(tot))
    return dict(shape=name, registry=registry is not None, n=n, l=l, l_g=resolve_l_g(l, l_g), P=f"{P:04x}", lp=lp, w_f=f["w_f"], w_pc=f["w_f"] + 1, L=L,
                n_P_logical=n_p, n_T_logical=f["ta_bits"], backends=per_backend,
                n_P=n_p, n_T=f["ta_bits"], layout={k: v for k, v in lay.items() if k != "bases"},
                summary={k: v for k, v in s.items() if k != "multi_site_squeeze_runs"},
                rv64imac=dict(sigma_L=old["sigma_L"], sites_with_grinding=old["sites_with_grinding"],
                         n_G=rv64imac.layout(n, l, lp)["n_G"]),
                akita_slots=pcs_terms, combined_interactive_log2=math.log2(comb))


CENSUS_N = (12, 17, 20, 22, 24)
# the full-program configuration without trusted advice (mode 0: w_f <= 15, no program slot, no
# per-slot Mosaic; the trace slot alone), the first Jolt proofs' configuration (J4 plan §1 item 6).
CENSUS_SMALL = dict(w_f=15, L=20)
CENSUS_SMALL_N = (12, 17, 20)
CENSUS_NO_TA_N = (20,)
# design C, the pair table at l' = 9 (point 1, n = 20, l = 14): the full set, and the operation-set classes of the
# paired guests (the honest prover's pair table, mtable::pairs): "mult., no division" (0009: the sets of bignum-mul,
# secp256k1-ecdsa-verify and p256-ecdsa-verify) and "mult., unsigned div. only" (0049: recover-ecdsa's class, its set
# 011b). The class "mult., signed div." has the full set's transcript.
CENSUS_DESIGN_C = ((20, 9),)
CENSUS_DESIGN_C_OPS = (FULL, 0x0009, 0x0049)
# the full set without an M table (l = l' = 0, no U): a run without M cycles (J2.3), whose sites are those of the
# P = 0 case at the same (shape, n) (J13.2); point 1 with trusted advice.
CENSUS_NO_TABLE_N = (17, 20)
# the general-row prefix (J10.2): the small shape at n = 17 with an explicit l = 14, P = full, l' = 0, no U, at
# l_g = L_G_MIN and its twin l_g = l, whose layouts differ in n_G (25 and 26). Every other case has l_g = l.
CENSUS_SPLIT = ("small", 17, 14, {L_G_MIN: 25, 14: 26})


def census_table(name, n, P):
    """(l, U) of a census case with an M table exactly when P != 0: l = max(L_MIN, n - 6) and the fixture's U (none for
    the small shape), or (0, None) for P = 0."""
    if P == 0:
        return 0, None
    return max(rv64m.L_MIN, n - 6), (None if name == "small" else 25 if name == "point1" else 16)


def census_specs():
    """The census cases (J13.3), each (shape, n, P, program mode, trusted advice, l', l, U, l_g):
    - points 1 and 2 (committed program, trusted advice) at n in CENSUS_N;
    - point 1 (committed program) without trusted advice at n in CENSUS_NO_TA_N;
    - the small full-program shape (w_f = 15, L = 20) without trusted advice at n in CENSUS_SMALL_N;
    each for P = 0 without U and for the full set at l = max(L_MIN, n - 6) (L_MIN = 8, mtable::L_MIN)
    with the fixture's U (none for the small shape), l' = 0; and design C: point 1 with trusted advice at
    (n, l') in CENSUS_DESIGN_C, P in CENSUS_DESIGN_C_OPS at l = n - 6, the fixture's U; and the full set without an
    M table: point 1 with trusted advice at n in CENSUS_NO_TABLE_N, l = l' = 0, no U (the twins of the P = 0 cases
    there); l_g = l (the full table) in each; and the general-row prefix pair CENSUS_SPLIT: the small shape at its n
    and explicit l, the full set, l' = 0, no U, at l_g = L_G_MIN and l_g = l. The default BitZ rule throughout."""
    out = [(name, n, P, "committed", True, 0) for name in FIXTURE_SHAPES for n in CENSUS_N for P in (0, FULL)]
    out += [("point1", n, P, "committed", False, 0) for n in CENSUS_NO_TA_N for P in (0, FULL)]
    out += [("small", n, P, "full", False, 0) for n in CENSUS_SMALL_N for P in (0, FULL)]
    out += [("point1", n, P, "committed", True, lp) for n, lp in CENSUS_DESIGN_C for P in CENSUS_DESIGN_C_OPS]
    out = [c + census_table(c[0], c[1], c[2]) for c in out]
    out += [("point1", n, FULL, "committed", True, 0, 0, None) for n in CENSUS_NO_TABLE_N]
    out = [c + (c[6],) for c in out]
    name, n, l, n_g = CENSUS_SPLIT
    out += [(name, n, FULL, "full", False, 0, l, None, l_g) for l_g in sorted(n_g)]
    return out


def census_case(name, n, P, registry, mode="committed", ta=True, lp=0, l=0, u=None, l_g=None):
    """One census configuration (J13.3, J4.4): the Jolt sites in transcript order with A's
    sites, each with its squeeze runs, at (l, l', U, l_g) as given (census_specs; l_g None: l). Shout's gamma, hence the
    program slot's claims, is the same for every run with an M table (12 Shout claims) and for every run without one
    (11)."""
    assert l == 0 or (P != 0 and rv64m.L_MIN <= l <= n), (n, P, l)
    l_g = resolve_l_g(l, l_g)
    assert l != 0 or lp == 0, (n, l, lp)
    assert P != 0 or u is None, (n, P, u)
    if name == "small":
        assert mode == "full" and not ta
        f = dict(CENSUS_SMALL, ta_bits=None)
        assert u is None, (name, n, u)
        program = None
    else:
        f = FIXTURE_SHAPES[name]
        assert mode == "committed"
        n_p = program_slot_bits(f["w_f"], image_words=f["image_words"], w=f["w"])
        program = (n_p, ROM_CLAIMS[FULL if l else 0] + IMAGE_CLAIMS + PROGRAM_REGISTER_LEAVES)
    pair = (1 << rv64m.OPS.index("MUL")) | (1 << rv64m.OPS.index("MULHU"))
    assert lp == 0 or (P & pair == pair and rv64m.L_MIN <= lp <= n), (n, P, lp)
    lg = frontend_sites(n, l, P, lp, f["w_f"], f["L"], program, (f["ta_bits"], 2) if ta else None,
                        u_log_bits=u, registry=registry, l_g=l_g)
    n_g = layout(n, l, lp, f["w_f"] + 1, u, l_g=l_g)["n_G"]
    if (name, n, l) == CENSUS_SPLIT[:3]:
        assert n_g == CENSUS_SPLIT[3][l_g], (name, n, l, l_g, n_g)
    lanes = check_lanes(lg.sites, n, l, lp, f["w_f"])
    assert (lanes is None) == (not has_m_lane(l)), \
        "message_words is set on DL-B's first gamma and Mosaic's alpha exactly in lane cases"
    # Runs per transcript instance (J13.1), indexed globally: the main instance's first, then the M lane's, then the
    # Trees M lane's. A fresh site's round starts a run, and so does the first site of an instance whatever its
    # freshness (sigma_M on main, Trees M's first gamma on its lane).
    runs, run_of = [], {}
    for transcript in bitz.INSTANCES:
        start = len(runs)
        for i, x in enumerate(lg.sites):
            if x["transcript"] != transcript:
                continue
            opens = x["fresh"] or len(runs) == start
            assert opens or x["multiplicity"] == 1, x
            first = len(runs) if opens else len(runs) - 1
            for k in range(x["multiplicity"]):
                if opens:
                    runs.append(dict(gate_bits=x["grind_bits"], loss=0, field=x["field"], transcript=transcript))
                else:
                    assert x["field"] == runs[-1]["field"], x
                runs[-1]["loss"] += x["loss"]
            run_of[i] = [first, len(runs) - 1]
    assert len(run_of) == len(lg.sites)
    sites = []
    for i, x in enumerate(lg.sites):
        site = dict(index=i, stage=x["stage"], role=x["role"], field=x["field"], kind=x["kind"], elements=x["elements"],
                    multiplicity=x["multiplicity"], loss=x["loss"], degree=x["degree"], grind_bits=x["grind_bits"],
                    fresh=x["fresh"], transcript=x["transcript"])
        if "round_message_words" in x:
            site["round_message_words"] = x["round_message_words"]
        if "message_words" in x:
            site["message_words"] = x["message_words"]
        site["runs"] = run_of[i]
        sites.append(site)
    ref = bitz.runs(lg)
    assert len(ref) == len(runs)
    for r, q in zip(runs, ref):
        assert (r["loss"], r["gate_bits"], r["field"], r["transcript"]) == (q["loss"], q["gate"], q["field"], q["transcript"]), (r, q)
        r["rate_log2"], r["within_target"] = q["rate_log2"], q["within_target"]
        assert q["within_target"], (name, n, P, q["sites"][:2])
        assert (r["rate_log2"] is None) == (r["loss"] == 0), r
    s = bitz.summary(lg)
    assert sum(x["loss"] * x["multiplicity"] for x in sites if x["kind"] != "seed") == s["sigma_L"]
    r1 = rv64imac.BITZ_RULE
    return dict(shape=name, n=n, l=l, l_g=l_g, P=f"{P:04x}", lp=lp, w_f=f["w_f"], L=f["L"], u_log_bits=u,
                program_mode=mode, n_P_logical=program[0] if program else None, trusted_advice=ta,
                n_T_logical=f["ta_bits"] if ta else None, window_log=registry["final_ram_window_log"],
                bitz_rule=dict(r1=r1.r1, s_max=r1.s_max, t_max=r1.t_max),
                n_G=n_g, sigma_L=s["sigma_L"], site_count=len(sites),
                run_count=len(runs), sites=sites, runs=runs)


def write_census(path, registry):
    """ledger-jolt-census.json: the census cases, one site or run per line (diffable). Returns its sha256 and a
    summary per case."""
    cases = [census_case(name, n, P, registry, mode, ta, lp, l, u, l_g) for name, n, P, mode, ta, lp, l, u, l_g in census_specs()]
    # the general-row prefix pair differs only in Mosaic's n_G rounds (one round per unit of n_G; the later sites' run
    # indices shift with them)
    lo, hi = [c for c in cases if (c["shape"], c["n"], c["l"]) == CENSUS_SPLIT[:3]]
    assert (lo["l_g"], hi["l_g"]) == (L_G_MIN, CENSUS_SPLIT[2]) and len(lo["sites"]) == len(hi["sites"])
    strip = lambda x: {k: v for k, v in x.items() if k != "runs"}  # noqa: E731
    diff = [(x["stage"], x["role"], x["multiplicity"], y["multiplicity"]) for x, y in zip(lo["sites"], hi["sites"])
            if strip(x) != strip(y)]
    assert len(diff) == 1 and diff[0][0] == "7.2 Mosaic" and diff[0][1].startswith("rounds") and \
        diff[0][3] - diff[0][2] == hi["n_G"] - lo["n_G"] == 1, diff
    lines = ['{"schema": ' + json.dumps(
        "per case: the kind-1 frontend sites in serial stage order (index, stage, role, field, kind, elements, "
        "multiplicity = rounds, loss per round, degree, grind_bits, fresh = a prover message or PoW nonce is absorbed "
        "before each round, transcript = the instance it is drawn on (main; m lane: the M block and its digest; trees "
        "m lane: Trees M, the pair table's tree and their digest), message_words = the words received before its draw "
        "where the ledger fixes them (DL-B's first gamma: delta_M; Mosaic's alpha: the Shout tree's w_f leaf values, "
        "then delta_TM), runs = [first, last]: a fresh site's round k is run first + k, a non-fresh site joins run "
        "first, and the first site of an instance starts a run), then the squeeze runs, per instance (the main "
        "transcript's, then the M lane's, then the Trees M lane's; gate_bits = the PoW before the run's first squeeze, loss, field, transcript, rate_log2: null for "
        "loss 0)") +
             ', "cases": [']
    for ci, c in enumerate(cases):
        head = {k: v for k, v in c.items() if k not in ("sites", "runs")}
        lines.append(" {" + json.dumps(head)[1:-1] + ', "sites": [')
        lines += ["  " + json.dumps(x, ensure_ascii=False) + ("," if i + 1 < len(c["sites"]) else "")
                  for i, x in enumerate(c["sites"])]
        lines.append(' ], "runs": [')
        lines += ["  " + json.dumps(r) + ("," if i + 1 < len(c["runs"]) else "") for i, r in enumerate(c["runs"])]
        lines.append(" ]}" + ("," if ci + 1 < len(cases) else ""))
    lines.append("]}")
    text = "\n".join(lines) + "\n"
    json.loads(text)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return dict(file=os.path.basename(path), sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                cases=[dict(shape=c["shape"], n=c["n"], l=c["l"], l_g=c["l_g"], P=c["P"], lp=c["lp"], program_mode=c["program_mode"],
                            trusted_advice=c["trusted_advice"], sigma_L=c["sigma_L"], site_count=c["site_count"],
                            run_count=c["run_count"]) for c in cases])


def closed_forms(registry=None):
    """sigma_L for P = 0 at the fixture shapes' parameters (w_f = 21, committed program, trusted advice; no U, whose
    claims change only Mosaic's alpha elements while U fits G's spare region), the program part alone (registry None) or with
    the EEI's sites."""
    out = {}
    for name in FIXTURE_SHAPES:
        f = FIXTURE_SHAPES[name]
        n_p = program_slot_bits(f["w_f"], image_words=f["image_words"], w=f["w"])     # logical sizes (J10.4)
        n_t = f["ta_bits"]
        vals = {n: bitz.summary(frontend_sites(n, 0, 0, 0, f["w_f"], f["L"], (n_p, ROM_CLAIMS[0] + IMAGE_CLAIMS + (PROGRAM_REGISTER_LEAVES if registry else 0)),
                                              (n_t, 2), registry=registry))["sigma_L"] for n in range(17, 33)}
        a = vals[18] - vals[17]
        c = vals[17] - 17 * a
        assert all(vals[n] == a * n + c for n in vals), name
        out[name] = dict(a=a, c=c, n_P=n_p, n_T=n_t, L=f["L"], w_f=f["w_f"])
    return out


def g_budget_table():
    """B8: spare bits of G per (n, l) for the 16 + 8 split against the 32-wide block, P = full, no pairs, with
    untrusted advice U of 2^u bits: the largest u that keeps n_G = n + 8, per n and l."""
    rows = []
    for n in range(17, 31):
        for l in (0, n - 6, n - 5):
            if l and l < 1:
                continue
            best = {}
            for tag, extra_bits in (("16+8", None), ("32", 16)):
                w_pc = 22
                ex = () if extra_bits is None else (("D.pc_32_pad", extra_bits),)
                lay0 = layout(n, l, 0, w_pc if extra_bits is None else 16, None, ex)
                if lay0["crosses"]:
                    best[tag] = None
                    continue
                u_max = None
                for u in range(3, n + 9):
                    if not layout(n, l, 0, w_pc if extra_bits is None else 16, u, ex)["crosses"]:
                        u_max = u
                best[tag] = dict(spare_bits=lay0["spare_bits"], u_max_log_bits=u_max)
            rows.append(dict(n=n, l=l, **best))
    return rows


def main():
    check_rv64imac_shape()
    l_eq_n = check_l_eq_n()
    print(f"ok: l = n (rv64m.md M4) on the Jolt layout: {l_eq_n['configurations']} configurations, "
          f"{l_eq_n['runs_checked']} runs and physical addresses, worst 2^{l_eq_n['worst_run_rate_log2']:.2f}")
    grid = check_grid()
    pcs = pcs_rows()
    forms = closed_forms()
    reg = dict(A_REGISTRY, final_ram_window_log=FIXTURE_WINDOW_LOG)
    forms_a = closed_forms(reg)
    tables = load_backends()
    backends = backend_rows(pcs, tables)
    out = dict(version="the prover: RV64IMAC (ledger_rv64imac.py) with the halfword code table of 2^w_f rows "
                       "(Shout w_f address rounds, D_S = 2^ceil(log2 w_f)), the PC as D.pc + D.pc_hi, the committed "
                       "program slot and the trusted-advice slot reduced by per-slot Mosaics, the RAM size L, and the "
                       "Jolt layout of G with public-zero halt and cause, the shift/load router batch and the lockstep address trees. The EEI registry sites: J6.5 and J8.4, in the entries marked registry; the "
                       "inlines: none (J11/J12: no new site).",
               target="per-query rate L_run/(|C| 2^gate) <= 2^-128 for every squeeze run",
               ranges=dict(w_f=[W_F_MIN, W_F_MAX], public_w_f_max=PUBLIC_W_F_MAX, L=[L_MIN, L_MAX], n=[9, 32]),
               grid=grid, closed_forms=forms, closed_forms_with_a_registry=forms_a,
               a_registry=reg, shapes=[], g_budget=g_budget_table(),
               claim_lists={name: claim_lists(name) for name in FIXTURE_SHAPES},
               whir_R=whir_r(tables),
               backends={b: dict(min_log_carriers=v["min"], max_log_carriers=v["max"],
                                 rows={kind: {str(k): r for k, r in v[kind].items()} for kind in ("trace", "precommitted")})
                         for b, v in backends.items() if b != "akita"},
               backend_sources={b: dict(path=path, sha256=hashlib.sha256(open(os.path.join(HERE, path), "rb").read())
                                        .hexdigest()) for b, (path, _) in BACKENDS.items()},
               akita_rows={k: dict(interactive_error_log2=v["interactive_error_log2"],
                                   min_margin_bits=v["min_margin_bits"]) for k, v in sorted(pcs.items())})
    for lists in out["claim_lists"].values():
        check_claim_lists(lists, reg)
    out["census"] = write_census(os.path.join(HERE, "ledger-jolt-census.json"), reg)
    for name, f in FIXTURE_SHAPES.items():
        for n in range(22, 31):
            out["shapes"].append(shape_entry(name, n, 0, 0, pcs))
            out["shapes"].append(shape_entry(name, n, n - 6, FULL, pcs, u_log_bits=25 if name == "point1" else 16))
            out["shapes"].append(shape_entry(name, n, 0, 0, pcs, registry=reg, backends=backends))
            out["shapes"].append(shape_entry(name, n, n - 6, FULL, pcs, u_log_bits=25 if name == "point1" else 16,
                                             registry=reg, backends=backends))
    with open(os.path.join(HERE, "ledger-jolt.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    sec = os.path.join(os.path.dirname(HERE), "sections")
    # Public text names the two fixture shapes by letter only (release overlay); the JSON keeps its keys.
    show = {"point1": "point 1", "point2": "point 2"}
    rows = []
    for e in out["shapes"]:
        if e["n"] not in (24, 26, 28, 30):
            continue
        s = e["summary"]
        rows.append(f'{show[e["shape"]]}{" + EEI" if e["registry"] else ""}&{e["n"]}&{e["l"]}&{e["w_f"]}&{e["L"]}&{e["rv64imac"]["sigma_L"]}&{s["sigma_L"]}&'
                    f'{e["rv64imac"]["n_G"]}&{e["layout"]["n_G"]}&{e["akita_slots"]["program"]["log_carriers"]}&'
                    f'{e["akita_slots"]["trusted_advice"]["log_carriers"]}&$2^{{{s["interactive_error_log2"]:.2f}}}$&'
                    f'$2^{{{e["combined_interactive_log2"]:.2f}}}$\\\\')
    with open(os.path.join(sec, "gen-jolt-totals.tex"), "w") as fh:
        fh.write("% generated by the Jolt ledger script (+ EEI: with the EEI registry sites); do not edit\n"
                 "\\begin{tabular}{lrrrrrrrrrrrr}\n\\toprule\n"
                 "shape & $n$ & $\\ell$ & $w_f$ & $L$ & $\\Sigma L$ (RV64IMAC) & $\\Sigma L$ (Jolt) & $n_G$ (RV64IMAC) & $n_G$ (Jolt) & "
                 "$\\log N_P$ & $\\log N_T$ & frontend error & with Akita\\\\\n\\midrule\n" + "\n".join(rows) +
                 "\n\\bottomrule\n\\end{tabular}\n")
    head = dict(vsxRuns=f'{grid["runs_checked"]:,}', vsxConfigs=f'{grid["configurations"]:,}',
                vsxWorst=f'{grid["worst_run_rate_log2"]:.2f}',
                vsxPointOnea=forms["point1"]["a"], vsxPointOnec=forms["point1"]["c"], vsxPointTwoa=forms["point2"]["a"],
                vsxPointTwoc=forms["point2"]["c"], vsxPointOneaEei=forms_a["point1"]["a"], vsxPointOnecEei=forms_a["point1"]["c"],
                vsxPointTwoaEei=forms_a["point2"]["a"], vsxPointTwocEei=forms_a["point2"]["c"],
                vsxRegConfigs=f'{grid["registry_configurations"]:,}',
                vsxPhysAddresses=f'{grid["physical_addresses_checked"]:,}',
                vsxPhysWorst=f'{grid["worst_physical_address_rate_log2"]:.2f}',
                vsxPairFreeConfigs=f'{grid["trees_m_fork_without_pair_table"]["configurations"]:,}',
                vsxKappaFourRate=f'{grid["trees_m_fork_without_pair_table"]["kappa_4_rate_log2"]:.2f}',
                vsxForkAddressRate=f'{grid["trees_m_fork_without_pair_table"]["fork_address_rate_log2"]:.2f}')
    with open(os.path.join(sec, "gen-jolt-headline.tex"), "w") as fh:
        fh.write("% generated by the Jolt ledger script: the figures the Jolt sections quote; do not edit\n"
                 + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in head.items()))
    # Per backend: the certified rows, the weakest site's margin over all rows (per-proof and precommitted slots), and
    # three point 1 configurations with A's sites (frontend + one opening per slot; the union bound, reported, not gated):
    # n = 24 without an M table (l = 0; P = 0's sites, as for every P at l = 0); a representative configuration with M
    # operations (n = 24, l = 17, the full M set, L = 23, U = 2^17 bits); and a fixture (n = 30, l = 29,
    # the full M set, the fixture's U) at the l' in {0, 30} with the larger Akita error, shown for every backend; a
    # fixture, not a maximum over each backend's admitted layouts (a pair table of 2^30 slots runs a second BitZ product,
    # with its own Round-1 seed: about one bit worse).
    brows = []
    point1_n24 = next(e for e in out["shapes"] if e["shape"] == "point1" and e["n"] == 24 and e["l"] == 0 and e["registry"])
    proved = shape_entry("point1", 24, 17, FULL, pcs, u_log_bits=17, registry=reg, backends=backends, L=23)
    worst = max((shape_entry("point1", 30, 29, FULL, pcs, lp=lp, u_log_bits=25, registry=reg, backends=backends) for lp in (0, 30)),
                key=lambda e: e["backends"]["akita"]["combined_interactive_log2"])
    combined = lambda e: (f'$2^{{{e["combined_interactive_log2"]:.2f}}}$' if e.get("admitted", True) else "--")
    for b, v in backends.items():
        margin = "--" if b == "akita" else "{:.3f}".format(min(r["min_run_margin_bits"] for kind in ("trace", "precommitted")
                                                                 for r in v[kind].values()))
        e = point1_n24["backends"][b]
        brows.append(f'{b}&$2^{{{v["min"]}}}\\dots2^{{{v["max"]}}}$&{margin}&'
                     f'{e["rows"]["trace"]}, {e["rows"]["program"]}, {e["rows"]["trusted_advice"]}&'
                     f'{combined(e)}&{combined(proved["backends"][b])}&{combined(worst["backends"][b])}\\\\')
    with open(os.path.join(sec, "gen-jolt-backends.tex"), "w") as fh:
        fh.write("% generated by the Jolt ledger script: the backends' certified rows (imported site tables re-checked; "
                 "row_runs: flock's exported runs exactly, WHIR's by the grind-headed bound); frontend + openings is the "
                 "single-proof interactive error (union bound, reported, not gated) for point 1 with the EEI registry sites: "
                 "n = 24 without an M table (l = 0), as proved (n = 24, l = 17, L = 23), and the fixture n = 30, l = 29 "
                 "at the l' in {0, 30} with the larger Akita error; -- where a slot has no row; do not edit\n"
                 "\\begin{tabular}{lp{1.6cm}p{1.3cm}p{1.7cm}p{1.4cm}p{1.7cm}p{1.7cm}}\n\\toprule\n"
                 "backend & rows (carriers) & weakest run over 128 (bits) & point 1, $n=24$, $\\ell=0$: rows (trace, program, advice) & "
                 "point 1, $n=24$, no M table & point 1 as proved ($n=24$, $\\ell=17$, $L=23$) & point 1 fixture ($n=30$, "
                 "$\\ell=29$, $\\ell'\\in\\{0,30\\}$ by Akita's error)\\\\\n\\midrule\n"
                 + "\n".join(brows) + "\n\\bottomrule\n\\end{tabular}\n")
    out["backend_summary"] = {b: dict(rows=[v["min"], v["max"]], point1_n24=point1_n24["backends"][b]) for b, v in backends.items()}
    # WHIR's per-role parameter set R: its layouts' PCS sites (the openings alone, no frontend), J10.3 and J10.5.
    short = dict(program="P", trusted_advice="T", trace="G")
    rrows = []
    for e in out["whir_R"]["layouts"]:   # the smallest and largest trace; [T, G] has [P, G]'s figures (one row, 2^15)
        if e["log_carriers"]["trace"] not in (WHIR_R_TRACE_LOGS[0], WHIR_R_TRACE_LOGS[-1]) or e["slots"][0] == "trusted_advice":
            continue
        slots = ", ".join("%s $2^{%d}$" % ("P or T" if x == "program" and len(e["slots"]) == 2 else short[x],
                                            e["log_carriers"][x]) for x in e["slots"])
        # braced: a cell opening with "[" right after a row end or \midrule would be read as its optional argument
        rrows.append(f'{{[{slots}]}}&{e["site_count"]}&$2^{{{e["union_log2"]:.2f}}}$&$2^{{{e["interactive_log2"]:.2f}}}$&'
                     f'$2^{{{e["weakest_run_log2"]:.2f}}}$&' + ("base" if len(e["slots"]) == 1 else "R") + "\\\\")
    with open(os.path.join(sec, "gen-jolt-whir-r.tex"), "w") as fh:
        fh.write("% generated by the Jolt ledger script: WHIR's per-role parameter set R (precommitted slots at rate 1/16, "
                 "the trace at rate 1/4, one opening per slot); the openings' sites only, from the two WHIR exports; "
                 "protocol R or the base digest (no precommitted slot); do not edit\n"
                 "\\begin{tabular}{lrrrrl}\n\\toprule\n"
                 "layout (carriers) & sites & union with grinding & interactive & weakest run & protocol\\\\\n\\midrule\n"
                 + "\n".join(rrows) + "\n\\bottomrule\n\\end{tabular}\n")
    with open(os.path.join(HERE, "ledger-jolt.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(dict(grid=grid, closed_forms=forms, closed_forms_with_a_registry=forms_a), indent=1))
    print("\n".join(rows))
    print("spec quotes", "checked" if check_quotes(out) else "MISSING")


def bits_per_cycle_phrase():
    """J9.1's committed bits per cycle, 227 + w_hi, over the admitted w_pc (W_F_MIN + 1 .. W_F_MAX + 1), as the phrase
    J18.2 PIOP-B5 quotes: runs of equal values, "227 at w_pc ≤ 16, 228 at 17, ..."."""
    runs = []
    for w_pc in range(W_F_MIN + 1, W_F_MAX + 2):
        b = 227 + w_hi(w_pc)
        if runs and runs[-1][2] == b:
            runs[-1][1] = w_pc
        else:
            runs.append([w_pc, w_pc, b])
    parts = []
    for i, (lo, hi, b) in enumerate(runs):
        where = f"w_pc ≤ {hi}" if i == 0 else (f"{lo}" if lo == hi else f"{lo}..{hi}")
        parts.append(f"{b} at {where}")
    return ", ".join(parts)


def check_quotes(out):
    """J10.5, J13 and fiat-shamir.md "the prover" quote ledger-jolt.json's figures verbatim (no recomputation)."""
    f, fa, g = out["closed_forms"], out["closed_forms_with_a_registry"], out["grid"]
    tm = g["trees_m_fork_without_pair_table"]
    point1_n24 = next(e for e in out["shapes"] if e["shape"] == "point1" and e["n"] == 24 and e["l"] == 0 and not e["registry"])
    point1_n24a = next(e for e in out["shapes"] if e["shape"] == "point1" and e["n"] == 24 and e["l"] == 0 and e["registry"])
    r3 = next(e for e in out["whir_R"]["layouts"] if len(e["slots"]) == 3 and e["log_carriers"]["trace"] == WHIR_R_TRACE_LOGS[-1])
    quotes = {
        os.path.join("specs", "binary-jolt", "jolt", "J13-fs.md"): [
            f'**{f["point1"]["a"]}n + {f["point1"]["c"]}**', f'**{fa["point1"]["a"]}n + {fa["point1"]["c"]}**',
            f'**{f["point2"]["a"]}n + {f["point2"]["c"]}**', f'**{fa["point2"]["a"]}n + {fa["point2"]["c"]}**',
            f'ΣL = {point1_n24["summary"]["sigma_L"]}', f'(the RV64IMAC protocol: {point1_n24["rv64imac"]["sigma_L"]};',
            f'{point1_n24a["summary"]["sigma_L"]} with A\'s sites',
            f'2^{point1_n24["summary"]["interactive_error_log2"]:.2f}', f'2^{point1_n24a["summary"]["interactive_error_log2"]:.2f}',
            f'2^{point1_n24["combined_interactive_log2"]:.2f}',
            f'{g["configurations"]:,} configurations ({g["registry_configurations"]:,} with A\'s',
            f'{g["runs_checked"]:,} squeeze runs', f'2^{g["worst_run_rate_log2"]:.2f}',
            f'{g["physical_addresses_checked"]:,} physical addresses, the worst at exactly 2^{g["worst_physical_address_rate_log2"]:.2f}',
            f'{tm["configurations"]:,} configurations with an M table and no pair table: κ_4\'s address at '
            f'2^{tm["kappa_4_rate_log2"]:.2f} and the fork address at 2^{tm["fork_address_rate_log2"]:.2f}'],
        os.path.join("specs", "binary-jolt", "jolt", "J18-delta.md"): [f"({bits_per_cycle_phrase()};"],
        os.path.join("specs", "binary-jolt", "jolt", "J10-slots.md"): [f'`{out["whir_R"]["protocol_R"]}`'] + [
            f'{e["site_count"]} sites, union with grinding 2^{e["union_log2"]:.2f}' for e in out["whir_R"]["layouts"]
            if e["log_carriers"]["trace"] == WHIR_R_TRACE_LOGS[-1] and e["slots"][0] != "trusted_advice"] + [
            f'interactive sum 2^{r3["interactive_log2"]:.2f}, weakest run 2^{r3["weakest_run_log2"]:.2f}'],
        os.path.join("specs", "binary-jolt", "fiat-shamir.md"): [
            f'**{fa["point1"]["a"]}n + {fa["point1"]["c"]}**', f'(without the sites of J8.4 and J6.5 and the register selectors\' terms: {f["point1"]["a"]}n + {f["point1"]["c"]})'],
    }
    for path, qs in quotes.items():
        text = open(os.path.join(ROOT, path), encoding="utf-8").read()
        for q in qs:
            assert q in text, (path, q)
    return True


def quotes_only():
    out = json.load(open(os.path.join(HERE, "ledger-jolt.json")))
    assert check_quotes(out)
    print("ok: J10-slots.md, J13-fs.md and fiat-shamir.md quote ledger-jolt.json")


if __name__ == "__main__":
    sys.exit(quotes_only() if "--quotes" in sys.argv[1:] else main())
