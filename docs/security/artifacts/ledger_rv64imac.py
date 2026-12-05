#!/usr/bin/env python3
"""T79 RV64IMAC Fiat-Shamir ledger: RV64IMAC (specs/binary-jolt/rv64imac.md) on top of BitZ.

The BitZ ledger (ledger_bitz.py, imported unchanged, with the M extension's ledger_rv64m.py under it) enumerates every frontend
site. The RV64IMAC protocol changes the CPU shape (rv64imac.md C3, C7) and adds no new kind of site:
- Shout (README 5.8): the table has one row per byte PC, 2^16 rows; the address rounds go from 14 to 16 (loss 2,
  1 bit each). The product tree keeps D = 16 (16 leaves, pc bits 0..15, instead of 14 padded to 16);
- register Twist (README 5.6): K = 64 cells; the address rounds go from 5 to 6 (loss 2, 1 bit). Trees B keep D = 8
  (6 leaves per address instead of 5);
- DL-C (README 5.10.4): its gamma has 23 elements instead of 20 (one more tree leaf per register address);
- Mosaic (README 7.2): alpha has 72 CPU elements instead of 73 (direct blocks 7, not 8: the RV64IMAC re-pack; DL-C
  sends static_trap, mem_fault, halt and we, not also active and target_fault; the Shout tree gives pc bits
  0..15, not 2..15). Every M and design C term is BitZ's;
- the committed layout has 232 bits per cycle (CPU_COMPONENTS below, from layout.json): G's variable count n_G
  and Mosaic's round count follow the placement rule of rv64m.md M12 with these components.
Every other site is BitZ's, in the same order with the same loss, grinding and freshness, under the RV64IMAC protocol's BitZ t rule
(bitz.md M12' as amended by the RV64IMAC protocol: t = clamp(log2 bits - 13, r1, 23), at most log2 bits; ledger_bitz.TRule): it
is BitZ's t = min(r1, l + 8) up to 2^30 bits per BitZ instance (l <= 22, l' <= 23 at r1 = 17), so it moves no shape
of n <= 24 but M9''s table at l = 23 (n = 24, with or without a pair table) and the pair table at l' = 24; elsewhere
only BitZ's own sites change (asserted). The A extension adds no site: AMOSWAP is one ordinary row, the other A instructions are sequences of ordinary rows (C5), and the
image's ROM, from which the verifier builds Shout's table, is public.

So sigma_L(the RV64IMAC protocol) = sigma_L(BitZ) + 6 + 2 (n_G(the RV64IMAC protocol) - n_G(BitZ)) for every configuration, with 3 + (n_G(the RV64IMAC protocol) -
n_G(BitZ)) more sites with 1 grinding bit: +4 and 2 sites for the 39 design C
configurations whose n_G drops (one Mosaic round fewer), +6 and 3 sites for every other configuration. The run structure is unchanged (the new sites are fresh
rounds). Neither A mode adds a site, and the public-memory cap (2^13 words, decision Q8) changes none: the public
memory is absorbed only as its digest and RAM Twist's rounds depend on n and L alone.

Self-checks (asserted): outside the four changed sites and Mosaic's rounds, the RV64IMAC protocol is BitZ (under the t rule) site for
site, for P = 0, every nonempty P class (5) and design C, n = 9..32; the t rule changes no site where it keeps
BitZ's shapes and only BitZ's sites where it moves one; every site and every squeeze run within the per-query target
(exactly, per challenge set, grinding counted) for every nonempty P class and P = 0, n = 9..32, l = 1..n-1; for
design C with P in {full set, {MUL, MULHU}}, n = 9..32, l = L_MIN..n-1, l' = L_MIN..n; and for every admitted r1
(12..=20, each with the t rule, so t up to 23) on the same ranges; l = n (rv64m.md M4: n_G = n + 10) on the same
classes and design C (check_l_eq_n); the closed forms for 17 <= n <= 32; the circuit artifacts give the counts used
here (232 bits, W = 212, 81 F2 rows and 22 F128 rows in the same padded sizes, 6-bit register addresses,
Shout on pc[0:16]); n_G(the RV64IMAC protocol) <= n_G(BitZ) everywhere and = for every configuration without a pair table.

Output: ledger-rv64imac.json and sections/gen-rv64imac-totals.tex, sections/gen-rv64imac-headline.tex, sections/gen-rv64imac-trule.tex
(the t rule's shapes for 25 <= n <= 32). Asserts that rv64imac.md quotes the closed forms, run counts, totals and
the t rule's figures, and bitz.md (M12' as amended) the t rule's kappa_0 and seed grinding.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger_rv64m as rv64m  # noqa: E402
import ledger_bitz as bitz  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CPU = os.path.join(ROOT, "artifacts", "protocol", "cpu", "ram20")
FULL = rv64m.FULL
BITZ_R1 = bitz.BITZ_R1
S_MAX, T_MAX = 13, 23                  # bitz::Profile::{S_MAX, T_MAX}: the RV64IMAC protocol's t rule (M12' as amended)
BITZ_RULE = bitz.TRule(BITZ_R1, S_MAX, T_MAX)
DIVREM_P = 0x1ff6                      # divrem's op set (the census's)

CPU_BITS = 232
# Committed per-cycle components in G order (rv64imac.md C3; layout.json committed blocks, README 4.1 as amended).
CPU_COMPONENTS = (("D.rest0", 64), ("Inc_reg", 64), ("Inc_ram", 64), ("D.pc", 16), ("D.rest1", 16),
                  ("D.cause", 4), ("D.rest2", 2), ("D.halt", 1), ("D.rest3", 1))
assert sum(b for _, b in CPU_COMPONENTS) == CPU_BITS
SHOUT_ADDRESS_ROUNDS = (14, 16)        # (BitZ, the RV64IMAC protocol): rows 2^14 (pc[2:16]) -> 2^16 (pc[0:16])
REGISTER_ADDRESS_ROUNDS = (5, 6)       # K = 32 -> 64
DL_C_CLAIMS = (20, 23)                 # 5 Z_b claims + 3 addresses x (5 -> 6) tree leaves
MOSAIC_CPU = (73, 72)                  # the CPU part of Mosaic's alpha (README 7.2)


def check_circuit():
    """The counts above are the emitted circuit's (artifacts/protocol/cpu/ram20, the RV64IMAC protocol)."""
    counts = json.load(open(os.path.join(CPU, "counts.json")))
    lay = json.load(open(os.path.join(CPU, "layout.json")))
    schema = json.load(open(os.path.join(CPU, "rom-schema.json")))
    assert counts["version"] == "magnetar-rv64imac-cpu-proto" and counts["committed_bits"] == CPU_BITS
    assert lay["committed_bits_per_cycle"] == CPU_BITS
    # Spartan's padded row counts (5 + 7 row rounds) and z (10 inner rounds) are BitZ's.
    assert rv64m.ceil_log2(counts["f2_rows"]) == 7 and rv64m.ceil_log2(counts["f128_rows"]) == 5, counts
    assert lay["z_bits"] == 10
    w = dict((n, b) for n, b in schema["rom_w_fields"])
    assert (w["ra1"], w["ra2"], w["wd"]) == (6, 6, 6) and "tmis" not in w and sum(w.values()) == 212
    assert schema["fetch_index"].startswith("pc[0:16]")
    blocks = {b["name"]: b for b in lay["blocks"]}
    for name in ("virtual.ra1", "virtual.ra2", "virtual.wa"):
        assert len(blocks[name]["columns"]) == REGISTER_ADDRESS_ROUNDS[1] and blocks[name]["size"] == 8
    assert len(blocks["direct.state.pc"]["columns"]) == SHOUT_ADDRESS_ROUNDS[1]
    direct = sorted((b for b in lay["blocks"] if b["kind"] == "direct"), key=lambda b: b["base"])
    # Mosaic item 1: one Spartan Z_b claim per direct block.
    assert len(direct) == 7, [b["name"] for b in direct]
    sizes = sorted((len(b["columns"]) for b in direct), reverse=True)
    assert sizes == [64, 16, 16, 4, 2, 1, 1], sizes


def frontend_sites(n, l, P=FULL, lp=0, r1=BITZ_RULE):
    """bitz.frontend_sites(n, l, P, lp, r1) with the RV64IMAC CPU shape (r1: the t rule's profile)."""
    old = bitz.frontend_sites(n, l, P=P, lp=lp, r1=r1)
    lg = bitz.Ledger()
    seen = dict(shout=0, reg=0, dlc=0, alpha=0, rounds=0)
    for site in old.sites:
        site = dict(site)
        st, role = site["stage"], site["role"]
        if st == "5.8 Shout" and role == "address rounds":
            assert site["multiplicity"] == SHOUT_ADDRESS_ROUNDS[0]
            site["multiplicity"] = SHOUT_ADDRESS_ROUNDS[1]
            site["note"] = "the RV64IMAC protocol: 2^16 rows, address pc[0:16]"
            seen["shout"] += 1
        elif st == "5.6 register Twist" and role == "address rounds":
            assert site["multiplicity"] == REGISTER_ADDRESS_ROUNDS[0]
            site["multiplicity"] = REGISTER_ADDRESS_ROUNDS[1]
            site["note"] = "the RV64IMAC protocol: K = 64 cells"
            seen["reg"] += 1
        elif st == "DL-C broadcast" and role.startswith("gamma"):
            assert site["elements"] == DL_C_CLAIMS[0], site
            site["elements"] = DL_C_CLAIMS[1]
            site["role"] = f"gamma ({DL_C_CLAIMS[1]} claims)"
            seen["dlc"] += 1
        elif st == "7.2 Mosaic" and role == "alpha":
            site["elements"] -= MOSAIC_CPU[0] - MOSAIC_CPU[1]
            seen["alpha"] += 1
        elif st == "7.2 Mosaic" and role.startswith("rounds"):
            assert site["multiplicity"] == bitz.layout(n, l, lp)["n_G"], (n, l, lp)
            site["multiplicity"] = layout(n, l, lp)["n_G"]
            seen["rounds"] += 1
        lg.sites.append(site)
    assert all(v == 1 for v in seen.values()), seen
    return lg


def layout(n, l, lp=0):
    """The placement rule of rv64m.md M12 (with design C's P.T, bitz.md M16) on the RV64IMAC CPU components."""
    comps = [(name, bits << n, 0, i) for i, (name, bits) in enumerate(CPU_COMPONENTS)]
    if l:
        comps += [(name, bits << l, 1, i) for i, (name, bits) in enumerate(rv64m.M_COMPONENTS)]
    if lp:
        comps.append(("P.T", bitz.PT_BITS << lp, 2, 0))
    comps.sort(key=lambda c: (-c[1], c[2], c[3]))
    base, bases = 0, {}
    for name, size, _, _ in comps + [("PI", rv64m.PI_BITS, 3, 0)]:
        base = -(-base // size) * size
        bases[name] = base
        base += size
    n_g = rv64m.ceil_log2(base)
    return dict(used_bits=base, n_G=n_g, log_carriers=n_g - 7, crosses=(n_g > n + 8), bases=bases)


def closed_form(n, l, P=FULL):
    """sigma_L (without kappa_0), 17 <= n <= 32, no pair table: BitZ's at the t rule's shape + 6, i.e.
    103n + 29l + 571 + bitz_loss(t, s) + 2[l >= n - 4] (103n + 81l + 562 + 2[l >= n - 4] for 9 <= l <= 22)."""
    return bitz.closed_form(n, l, P, r1=BITZ_RULE) + 6


def closed_form_pairs(n, l, lp, P=FULL):
    """sigma_L (without the kappa_0's), 17 <= n <= 32, with a pair table: BitZ's at the t rule's shapes + 6
    + 2 (n_G(the RV64IMAC protocol) - n_G(BitZ))."""
    return (bitz.closed_form_pairs(n, l, lp, P, r1=BITZ_RULE) + 6
            + 2 * (layout(n, l, lp)["n_G"] - bitz.layout(n, l, lp)["n_G"]))


def bitz_shapes(l, lp, r1):
    """The BitZ shapes of a configuration: M9''s (the single table's with a pair table) and the pair stage's."""
    return (bitz.single_shape(l, r1) if lp else bitz.bitz_shape(l, r1), bitz.bitz_shape(lp - 1, r1) if lp else None)


def check_t_rule(n, l, P, lp=0):
    """The t rule against BitZ's t = min(r1, l + 8): the same sites wherever both give the same shapes, and only
    BitZ's own sites ("M product: BitZ", "M pairs: BitZ") differ where a shape moves. Returns whether one moved."""
    moved = P != 0 and bitz_shapes(l, lp, BITZ_R1) != bitz_shapes(l, lp, BITZ_RULE)
    old = bitz.frontend_sites(n, l, P=P, lp=lp, r1=BITZ_R1).sites
    new = bitz.frontend_sites(n, l, P=P, lp=lp, r1=BITZ_RULE).sites
    if not moved:
        assert old == new, (n, l, P, lp)
    else:
        def strip(sites):
            return [x for x in sites if not x["stage"].endswith(": BitZ")]
        assert strip(old) == strip(new) and old != new, (n, l, P, lp)
        # Only beyond 2^30 bits per BitZ instance (l + 8 >= 31 or l' + 7 >= 31 at r1 = 17).
        assert l + 8 >= BITZ_R1 + S_MAX + 1 or lp + 7 >= BITZ_R1 + S_MAX + 1, (n, l, lp)
    return moved


def check_against_bitz(n, l, P, lp=0):
    """Site for site: the RV64IMAC protocol = BitZ (both under the t rule) outside the four changed sites and Mosaic's rounds."""
    old = list(bitz.frontend_sites(n, l, P=P, lp=lp, r1=BITZ_RULE).sites)
    new = list(frontend_sites(n, l, P=P, lp=lp).sites)
    assert len(old) == len(new)
    changed = 0
    for a, b in zip(old, new):
        if a != b:
            changed += 1
            assert (a["stage"], a["loss"], a["grind_bits"], a["fresh"]) == (b["stage"], b["loss"], b["grind_bits"],
                                                                           b["fresh"]), a
    assert changed <= 5, (n, l, P, lp, changed)
    s_old = bitz.summary(bitz.frontend_sites(n, l, P=P, lp=lp, r1=BITZ_RULE))
    s_new = bitz.summary(frontend_sites(n, l, P=P, lp=lp))
    dg = layout(n, l, lp)["n_G"] - bitz.layout(n, l, lp)["n_G"]
    assert dg in (0, -1) and (dg == 0 or lp), (n, l, P, lp, dg)
    assert s_new["sigma_L"] == s_old["sigma_L"] + 6 + 2 * dg, (n, l, P, lp)
    assert s_new["sites_with_grinding"] == s_old["sites_with_grinding"] + 3 + dg
    assert s_new["multi_site_runs"] == s_old["multi_site_runs"]
    return dg


def check_frontend(n, l, P, lg, s, lp=0):
    assert s["all_runs_within_target"], (n, l, P, lp)
    assert all(bitz.rv64m_site_ok(x) for x in lg.sites), (n, l, P, lp)
    if lp:
        d = rv64m.ceil_log2(n)
        want = (22 if n >= 17 else 21) + d - 1 + (l + 3 <= n)
        assert s["multi_site_runs"] == want, (n, l, P, lp, s["multi_site_runs"])
        if 17 <= n <= 32 and lp >= 10:
            assert s["sigma_L"] == closed_form_pairs(n, l, lp, P), (n, l, lp, s["sigma_L"])
        return
    if 17 <= n <= 32:
        assert s["sigma_L"] == closed_form(n, l, P), (n, l, P, s["sigma_L"])
        assert s["multi_site_runs"] == (16 if P == 0 else 22), (n, l, P, s["multi_site_runs"])
    elif 9 <= n <= 16 and P != 0:
        assert s["multi_site_runs"] == 21, (n, l, P, s["multi_site_runs"])


def check_profile_range(classes):
    """bitz.check_profile_range on the RV64IMAC sites: every admitted r1 with the t rule (t up to 23 from 2^36 bits on),
    every class, design C."""
    checked, worst = 0, -1e9

    def check(lg, where):
        nonlocal checked, worst
        assert all(bitz.rv64m_site_ok(x) for x in lg.sites), where
        for r in bitz.runs(lg):
            assert r["within_target"], (where, r["sites"][:2])
            checked += 1
            worst = max(worst, r["rate_log2"])

    for r1 in [bitz.TRule(r, S_MAX, T_MAX) for r in bitz.R1_RANGE]:
        for members in classes.values():
            for n in range(9, 33):
                for l in range(1, n):
                    check(frontend_sites(n, l, P=members[0], r1=r1), (r1, n, l, members[0]))
        for n in range(9, 33):
            check(frontend_sites(n, 0, P=0, r1=r1), (r1, n, 0, 0))
        for P in (FULL, 0x0009):
            for n in range(9, 33):
                for l in range(rv64m.L_MIN, n):
                    for lp in range(rv64m.L_MIN, n + 1):
                        check(frontend_sites(n, l, P=P, lp=lp, r1=r1), (r1, n, l, P, lp))
    return checked, worst


def check_l_eq_n(classes):
    """l = n (more than T/2 M cycles, rv64m.md M4): N = 2^(n+3) (n_G = n + 10, one more Mosaic round). For n = 9..32,
    every nonempty P class and, with a pair table, P in {full set, {MUL, MULHU}} and every l' in L_MIN..n: the site
    comparison with BitZ and the t rule's (check_against_bitz, check_t_rule), check_frontend's run counts and closed
    forms (closed_form's 2[l = n] from BitZ's), and every site and run within the per-query target for every admitted r1
    with the t rule. Returns (configurations, runs checked, worst run rate log2)."""
    configs, checked, worst = 0, 0, -1e9

    def check(n, P, lp, r1):
        nonlocal configs, checked, worst
        assert layout(n, n, lp)["n_G"] == n + 10, (n, lp)
        lg = frontend_sites(n, n, P=P, lp=lp, r1=r1)
        assert all(bitz.rv64m_site_ok(x) for x in lg.sites), (r1, n, P, lp)
        for r in bitz.runs(lg):
            assert r["within_target"], ((r1, n, P, lp), r["sites"][:2])
            checked += 1
            worst = max(worst, r["rate_log2"])
        if r1 == BITZ_RULE:
            assert check_against_bitz(n, n, P, lp) == 0, (n, P, lp)
            check_t_rule(n, n, P, lp)
            check_frontend(n, n, P, lg, bitz.summary(lg), lp)
        configs += 1

    for r1 in [bitz.TRule(r, S_MAX, T_MAX) for r in bitz.R1_RANGE]:
        for members in classes.values():
            for n in range(9, 33):
                check(n, members[0], 0, r1)
        for P in (FULL, 0x0009):
            for n in range(9, 33):
                for lp in range(rv64m.L_MIN, n + 1):
                    check(n, P, lp, r1)
    return configs, checked, worst


def entry_for(n, l, P, pcs, with_sites, lp=0):
    lg = frontend_sites(n, l, P=P, lp=lp)
    s = bitz.summary(lg)
    check_frontend(n, l, P, lg, s, lp)
    lay = layout(n, l, lp)
    p = pcs[str(lay["log_carriers"])]
    comb = 2.0 ** s["interactive_error_log2"] + p["interactive_error_num"] / p["interactive_error_den"]
    old = bitz.summary(bitz.frontend_sites(n, l, P=P, lp=lp))
    e = dict(layout={k: v for k, v in lay.items() if k != "bases"},
             summary={k: v for k, v in s.items() if k != "multi_site_squeeze_runs"},
             bitz=dict(sigma_L=old["sigma_L"], sites_with_grinding=old["sites_with_grinding"],
                      n_G=bitz.layout(n, l, lp)["n_G"]),
             pcs=dict(log_carriers=lay["log_carriers"], interactive_error_log2=p["interactive_error_log2"]),
             combined_interactive_log2=math.log2(comb))
    if with_sites:
        e["sites"] = lg.sites
        e["multi_site_squeeze_runs"] = s["multi_site_squeeze_runs"]
    return e


def stage_elements(l, t, s_):
    """K-sized words of M9' at 2^l rows and BitZ shape (t, s) (bitz.proof_elements at any shape)."""
    return 3 * l + 6 + 3 + 2 ** s_ + 3 * (t * (t - 1) // 2 + t * s_) + 2 * t + 2 * t + 1 + 4


def bitz_figures(t, s_, elements, old):
    """One BitZ instance under the t rule: shape, kappa_0, the seed's grinding, its words, the verifier's
    exponentiations, and BitZ's shape (t, s, words) beside."""
    r = bitz.round1_params(t, t + s_)
    return dict(t=t, s=s_, log2_bits=t + s_, log2_kappa0=r["log2_kappa0"], seed_grind_bits=r["grind_bits"],
                proof_elements=elements, exponentiations=2 ** t + 2 ** s_, bitz=old)


def t_rule_entry(n, l, P, lp=0):
    """A configuration under the t rule: its BitZ instances (bitz_figures) and the frontend's summary (sigma_L,
    the single-copy error with every kappa_0, the runs)."""
    lg = frontend_sites(n, l, P=P, lp=lp)
    s = bitz.summary(lg)
    assert s["all_runs_within_target"], (n, l, P, lp)
    e = dict(n=n, l=l, P=f"{P:04x}", lp=lp, n_G=layout(n, l, lp)["n_G"],
             summary={k: v for k, v in s.items() if k != "multi_site_squeeze_runs"})
    t, s_ = bitz.single_shape(l, BITZ_RULE) if lp else bitz.bitz_shape(l, BITZ_RULE)
    to, so = bitz.single_shape(l) if lp else bitz.bitz_shape(l)
    e["product"] = bitz_figures(t, s_, stage_elements(l, t, s_), dict(t=to, s=so, proof_elements=stage_elements(l, to, so)))
    if lp:
        t, s_ = bitz.bitz_shape(lp - 1, BITZ_RULE)
        to, so = bitz.bitz_shape(lp - 1)
        e["pairs"] = bitz_figures(t, s_, stage_elements(lp - 1, t, s_) + 1,
                                  dict(t=to, s=so, proof_elements=stage_elements(lp - 1, to, so) + 1))
    return e


def headline(out):
    """The figures delta-rv64imac.tex and rv64imac.md quote, as TeX macros (name -> text)."""
    a = closed_form(18, 10) - closed_form(17, 10)
    b = closed_form(17, 11) - closed_form(17, 10)
    c = closed_form(17, 10) - 17 * a - 10 * b
    # t = 17 up to l = 22; the t rule's BitZ term in general (bitz.bitz_loss at its shape).
    assert all(closed_form(n, l) == a * n + b * l + c + 2 * (l >= n - 4) for n in range(17, 33) for l in range(9, min(n, 23)))
    assert all(closed_form(n, l) == a * n + 29 * l + (c + 9) + bitz.bitz_loss(*bitz.bitz_shape(l, BITZ_RULE))
               + 2 * (l >= n - 4) for n in range(17, 33) for l in range(1, n))
    z = closed_form(17, 0, 0) - 17 * (closed_form(18, 0, 0) - closed_form(17, 0, 0))
    za = closed_form(18, 0, 0) - closed_form(17, 0, 0)
    assert all(closed_form(n, 0, 0) == za * n + z for n in range(17, 33))
    census = {(e["n"], e["l"], e["P"], e["lp"]): e["summary"] for e in out["census"]}
    e2220, rv = out["frontend"][22][20], out["op_sets"]["0000"][22][0]
    big = out["pairs"][24][22]
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    moved = out["n_G_moved"]
    tr = out["t_rule"]
    tbig, tdiv = tr["bignum_mul"], tr["divrem"]
    return dict(vimCfN=a, vimCfL=b, vimCfC=c, vimCfZeroN=za, vimCfZeroC=z,
                vimRuns=e2220["summary"]["multi_site_runs"], vimRunsZero=rv["summary"]["multi_site_runs"],
                vimSigmaTT=e2220["summary"]["sigma_L"], vimSigmaTTOld=e2220["bitz"]["sigma_L"],
                vimErrTT=f2(e2220["summary"]["interactive_error_log2"]),
                vimSigmaErrTT=f2(e2220["summary"]["sigma_L_error_log2"]),
                vimGrindSitesTT=e2220["summary"]["sites_with_grinding"],
                vimGrindSitesTTOld=e2220["bitz"]["sites_with_grinding"],
                vimSigmaRV=rv["summary"]["sigma_L"], vimErrRV=f2(rv["summary"]["interactive_error_log2"]),
                vimCoTT=f2(e2220["combined_interactive_log2"]),
                vimSmallEight=census[(12, 8, "1fff", 0)]["sigma_L"],
                vimSmallZero=census[(12, 0, "0000", 0)]["sigma_L"],
                vimSigmaBig=big["summary"]["sigma_L"], vimNgBig=big["layout"]["n_G"],
                vimMovedAll=moved["n_9_32"], vimMovedAdm=moved["n_17_24"],
                vimRangeRuns=f'{out["profile_range"]["runs_checked"]:,}',
                vimWorst=f2(out["profile_range"]["worst_run_rate_log2"]),
                # The t rule (M12' as amended).
                vimTMoved=f'{tr["moved"]["n_9_32"]:,}', vimTMovedAdm=tr["moved"]["n_17_24"],
                vimTKappaRow="| κ₀ | " + " | ".join(f'2^{tr["seed"][t]["log2_kappa0"]:.2f}' for t in range(17, 24)) + " |",
                vimTGrindRow="| seed grinding (bits) | " + " | ".join(str(tr["seed"][t]["grind_bits"]) for t in range(17, 24)) + " |",
                vimTKappaTT=f2(tr["seed"][22]["log2_kappa0"]), vimTGrindTT=tr["seed"][22]["grind_bits"],
                vimTKappaTop=f2(tr["seed"][23]["log2_kappa0"]), vimTGrindTop=tr["seed"][23]["grind_bits"],
                vimTBigErr=f2(tbig[30]["summary"]["interactive_error_log2"]),
                vimTDivErr=f2(tdiv[30]["summary"]["interactive_error_log2"]),
                vimTBigElems=f'{tbig[30]["pairs"]["proof_elements"]:,}',
                vimTBigElemsOld=f'{tbig[30]["pairs"]["bitz"]["proof_elements"]:,}',
                vimTDivElems=f'{tdiv[30]["product"]["proof_elements"]:,}',
                vimTDivElemsOld=f'{tdiv[30]["product"]["bitz"]["proof_elements"]:,}')


def check_quotes(h, out):
    """rv64imac.md quotes the closed forms, run counts and totals verbatim; fiat-shamir.md its base tables."""
    path = os.path.join(ROOT, "specs", "binary-jolt", "rv64imac.md")
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for q in [f"**{h['vimCfN']}n + {h['vimCfL']}ℓ + {h['vimCfC']} + 2·[ℓ ≥ n − 4]**",
              f"**{h['vimCfZeroN']}n + {h['vimCfZeroC']}**",
              f"At (n, ℓ) = (22, 20) ΣL = {h['vimSigmaTT']}, with {h['vimGrindSitesTT']} grinding sites; "
              f"the single-proof frontend error is 2^{h['vimErrTT']}",
              f"ΣL = {h['vimSigmaRV']} at n = 22 for an RV64I image",
              f"{h['vimMovedAll']} design C configurations",
              f"{h['vimRangeRuns']} squeeze runs",
              # The t rule (C7).
              f"it moves BitZ's shape in {h['vimTMoved']} full-set configurations",
              f"({h['vimTMovedAdm']} with n ≤ 24: ℓ = 23 or ℓ′ = 24)",
              f"κ₀ = 2^{h['vimTKappaTT']} and {h['vimTGrindTT']} grinding bits",
              f"2^{h['vimTKappaTop']} and {h['vimTGrindTop']} bits at t = 23",
              f"sends {h['vimTBigElems']} words and its single-proof frontend",
              f"error is 2^{h['vimTBigErr']}; divrem's table",
              f"sends {h['vimTDivElems']} words, error 2^{h['vimTDivErr']}"]:
        assert q in text, ("rv64imac.md", q)
    # fiat-shamir.md's base tables: an image without M operations (op set 0000, L_ram = 20) at n = 17, 20, 22, 24:
    # ΣL and the single-copy frontend error, the grinding work, and the sites with b ≥ 1 (linear in n).
    base = {n: out["op_sets"]["0000"][n][0]["summary"] for n in range(17, 25)}
    ga = base[18]["sites_with_grinding"] - base[17]["sites_with_grinding"]
    gc = base[17]["sites_with_grinding"] - 17 * ga
    assert all(s["sites_with_grinding"] == ga * n + gc for n, s in base.items()), "grinding sites not linear in n"
    ns = (17, 20, 22, 24)
    work = [str(base[n]["grinding_work_sum_2b"]) for n in ns]
    with open(os.path.join(ROOT, "specs", "binary-jolt", "fiat-shamir.md"), encoding="utf-8") as f:
        fs = f.read()
    for q in [f"| {n} | {base[n]['sigma_L']} | 2^{base[n]['interactive_error_log2']:.2f} |" for n in ns] + [
              f"it is {', '.join(work[:-1])} and {work[-1]} hash calls at n = 17, 20, 22 and 24",
              f"There are {ga}n + {gc} sites with b ≥ 1 ({base[22]['sites_with_grinding']} at n = 22)"]:
        assert q in fs, ("fiat-shamir.md", q)
    # bitz.md M12' as amended: the t rule's kappa_0 and seed grinding.
    with open(os.path.join(ROOT, "specs", "binary-jolt", "bitz.md"), encoding="utf-8") as f:
        bz = f.read()
    for q in [h["vimTKappaRow"], h["vimTGrindRow"]]:
        assert q in bz, ("bitz.md", q)
    return True


def _ints(d):
    """JSON object keys back to ints where they are ints (ledger-rv64imac.json read back)."""
    if isinstance(d, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() and (k == "0" or k[0] != "0") else k): _ints(v)
                for k, v in d.items()}
    if isinstance(d, list):
        return [_ints(x) for x in d]
    return d


def quotes_only():
    """--quotes: re-derive the headline from ledger-rv64imac.json (no recomputation) and check the spec's quotes."""
    out = _ints(json.load(open(os.path.join(HERE, "ledger-rv64imac.json"))))
    head = headline(out)
    assert check_quotes(head, out), "rv64imac.md is missing"
    sec = os.path.join(os.path.dirname(HERE), "sections")
    with open(os.path.join(sec, "gen-rv64imac-headline.tex"), "w") as f:
        f.write("% generated by the RV64IMAC ledger script: the figures the RV64IMAC section quotes; do not edit\n"
                + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in head.items() if not k.endswith("Row")))
    print("ok: rv64imac.md quotes ledger-rv64imac.json")


def write_tex(out):
    """The sections' gen-rv64imac-*.tex from `out` (release overlay: current values only, version-free)."""
    sec = os.path.join(os.path.dirname(HERE), "sections")
    rows = []
    for n, l, P, lp, label in ((20, 18, FULL, 0, "full"), (22, 20, FULL, 0, "full"), (24, 22, FULL, 0, "full"),
                               (22, 0, 0, 0, "RV64I"), (24, 0, 0, 0, "RV64I"), (22, 8, 0x0009, 20, "pairs"),
                               (24, 8, 0x0009, 22, "pairs")):
        e = (out["pairs"][n][lp] if lp else out["op_sets"]["0000"][n][0] if P == 0 else out["frontend"][n][l])
        s = e["summary"]
        pair = f" ($\\ell'={lp}$)" if lp else ""   # outside the f-string below: Python < 3.12 allows no backslash there
        rows.append(f'{n}&{l}&{label}{pair}&{s["sigma_L"]}&'
                    f'{s["sites_with_grinding"]}&{s["multi_site_runs"]}&'
                    f'{e["layout"]["n_G"]}&$2^{{{s["interactive_error_log2"]:.2f}}}$&'
                    f'$2^{{{e["combined_interactive_log2"]:.2f}}}$\\\\')
    with open(os.path.join(sec, "gen-rv64imac-totals.tex"), "w") as f:
        f.write("% generated by the RV64IMAC ledger script; do not edit\n"
                "\\begin{tabular}{rrlrrrrrr}\n\\toprule\n"
                "$n$ & $\\ell$ & image & $\\Sigma L$ & $b{\\ge}1$ & "
                "runs & $n_G$ & frontend error & with PCS\\\\\n\\midrule\n"
                + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    trows = []
    for n in range(25, 33):
        for name, e, key, size in (("bignum-mul", out["t_rule"]["bignum_mul"][n], "pairs", f"$\\ell'={n - 2}$"),
                                   ("divrem", out["t_rule"]["divrem"][n], "product", f"$\\ell={n - 2}$")):
            b = e[key]
            trows.append(f'{n}&{name}&{size}&$2^{{{b["log2_bits"]}}}$&{b["t"]}, {b["s"]}&'
                         f'{b["proof_elements"]:,}&$2^{{{b["log2_kappa0"]:.2f}}}$&'
                         f'{b["seed_grind_bits"]}&$2^{{{e["summary"]["interactive_error_log2"]:.2f}}}$\\\\')
    with open(os.path.join(sec, "gen-rv64imac-trule.tex"), "w") as f:
        f.write("% generated by the RV64IMAC ledger script: BitZ's t rule beyond the implemented range (n <= 24); do not edit\n"
                "\\begin{tabular}{rllrlrrrr}\n\\toprule\n"
                "$n$ & workload & table & bits & $t,s$ & words & $\\kappa_0$ & "
                "$b_{\\rm seed}$ & frontend error\\\\\n\\midrule\n" + "\n".join(trows) + "\n\\bottomrule\n\\end{tabular}\n")
    head = headline(out)
    with open(os.path.join(sec, "gen-rv64imac-headline.tex"), "w") as f:
        f.write("% generated by the RV64IMAC ledger script: the figures the RV64IMAC section quotes; do not edit\n"
                + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in head.items() if not k.endswith("Row")))
    return rows, head


def tex_only():
    """--tex: re-emit the sections' tables from ledger-rv64imac.json (no recomputation)."""
    write_tex(_ints(json.load(open(os.path.join(HERE, "ledger-rv64imac.json")))))
    print("ok: gen-rv64imac-*.tex from ledger-rv64imac.json")


def main():
    if "--quotes" in sys.argv[1:]:
        return quotes_only()
    if "--tex" in sys.argv[1:]:
        return tex_only()
    check_circuit()
    pcs = json.load(open(os.path.join(HERE, "pcs_sites_base.json")))["per_log_carriers"]
    classes = {}
    for P in range(1, FULL + 1):
        classes.setdefault(rv64m.opset_signature(P), []).append(P)
    assert len(classes) == 5
    moved, t_moved = [], []
    for n in range(9, 33):
        check_against_bitz(n, 0, 0)
        check_t_rule(n, 0, 0)
        lg = frontend_sites(n, 0, P=0)
        check_frontend(n, 0, 0, lg, bitz.summary(lg))
        for members in classes.values():
            rep = members[0]
            for l in range(1, n):
                check_against_bitz(n, l, rep)
                if check_t_rule(n, l, rep) and FULL in members:
                    t_moved.append((n, l, 0))
                lg = frontend_sites(n, l, P=rep)
                check_frontend(n, l, rep, lg, bitz.summary(lg))
        for P in (FULL, 0x0009):
            for l in range(rv64m.L_MIN, n):
                for lp in range(rv64m.L_MIN, n + 1):
                    if check_against_bitz(n, l, P, lp) and P == FULL:
                        moved.append((n, l, lp))
                    if check_t_rule(n, l, P, lp) and P == FULL:
                        t_moved.append((n, l, lp))
                    lg = frontend_sites(n, l, P=P, lp=lp)
                    check_frontend(n, l, P, lg, bitz.summary(lg), lp)
    range_runs, range_worst = check_profile_range(classes)
    l_eq_n = check_l_eq_n(classes)

    out = dict(version="RV64IMAC RV64IMAC: BitZ (ledger_bitz.py) with Shout on pc[0:16] (16 address rounds), the "
                       "register Twist on 64 cells (6 address rounds), DL-C's 23 claims, Mosaic's 72 CPU claims and "
                       "the 232-bit committed layout",
               target="per-query rate L_run/(|C| 2^gate) <= 2^-128 for every squeeze run (|C| = 2^128 over K, p over F_p)",
               changes=dict(shout_address_rounds=SHOUT_ADDRESS_ROUNDS, register_address_rounds=REGISTER_ADDRESS_ROUNDS,
                            dl_c_claims=DL_C_CLAIMS, mosaic_cpu_claims=MOSAIC_CPU, cpu_bits=[236, CPU_BITS],
                            cpu_components=CPU_COMPONENTS),
               closed_form=dict(full="sigma_L (without kappa_0) = BitZ's + 6 at the t rule's shapes: 103n + 29l + 571 "
                                     "+ bitz_loss(t, s) + 2[l >= n-4] (17 <= n <= 32, 1 <= l <= n-1), i.e. 103n + 81l + "
                                     "562 + 2[l >= n-4] for 9 <= l <= 22 (t = 17); 103n + 428 for P = 0",
                                pairs="BitZ's + 6 + 2 (n_G(the RV64IMAC protocol) - n_G(BitZ))",
                                runs="22 multi-site runs (17 <= n <= 32), 21 (9 <= n <= 16), 16 for P = 0; design C "
                                     "as BitZ"),
               n_G_moved=dict(n_9_32=len(moved), n_17_24=sum(1 for c in moved if 17 <= c[0] <= 24),
                              configurations=moved),
               t_rule=dict(rule="BitZ's t = clamp(log2 bits - 13, r1, 23), at most log2 bits (bitz::Profile::t_for, "
                                "bitz.md M12' as amended by the RV64IMAC protocol); BitZ: t = min(r1, log2 bits)",
                           r1=BITZ_R1, s_max=S_MAX, t_max=T_MAX,
                           moved=dict(n_9_32=len(t_moved), n_17_24=sum(1 for c in t_moved if 17 <= c[0] <= 24),
                                      configurations=[c for c in t_moved if c[0] <= 24]),
                           seed={t: dict(log2_bits=t + S_MAX, **bitz.round1_params(t, t + S_MAX)) for t in range(17, 24)},
                           bignum_mul={n: t_rule_entry(n, rv64m.L_MIN, 0x0009, n - 2) for n in range(17, 33)},
                           divrem={n: t_rule_entry(n, n - 2, DIVREM_P) for n in range(17, 33)},
                           largest={n: t_rule_entry(n, n - 1, FULL) for n in range(17, 33)}),
               profile_range=dict(r1=[min(bitz.R1_RANGE), max(bitz.R1_RANGE)], t_rule=[S_MAX, T_MAX],
                                  runs_checked=range_runs, worst_run_rate_log2=range_worst),
               frontend={}, op_sets={}, pairs={}, census=[])
    for n in range(17, 25):
        out["frontend"][n] = {l: entry_for(n, l, FULL, pcs, l in (8, n - 4, n - 2)) for l in range(1, n)}
    for key, P in rv64m.OP_SETS.items():
        if P == FULL:
            continue
        out["op_sets"][key] = {n: ({0: entry_for(n, 0, 0, pcs, n == 22)} if P == 0 else
                                   {l: entry_for(n, l, P, pcs, False) for l in range(1, n)})
                               for n in range(17, 25)}
    out["pairs"] = {n: {lp: entry_for(n, rv64m.L_MIN, 0x0009, pcs, lp in (n - 2, n - 1), lp)
                        for lp in range(rv64m.L_MIN, n + 1)} for n in range(17, 25)}
    for n, l, P, lp in [c + (0,) for c in rv64m.CENSUS] + bitz.CENSUS_PAIRS:
        lg = frontend_sites(n, l, P=P, lp=lp)
        s = bitz.summary(lg)
        check_frontend(n, l, P, lg, s, lp)
        out["census"].append(dict(n=n, l=l, P=f"{P:04x}", lp=lp, summary={k: v for k, v in s.items()
                                                                            if k != "multi_site_squeeze_runs"},
                                  sites=lg.sites, multi_site_squeeze_runs=s["multi_site_squeeze_runs"]))
    with open(os.path.join(HERE, "ledger-rv64imac.json"), "w") as f:
        json.dump(out, f, indent=1)

    rows, head = write_tex(out)
    quoted = check_quotes(head, out)
    print("ok: the RV64IMAC protocol = BitZ outside Shout's and the register Twist's address rounds, DL-C's gamma and Mosaic "
          f"(n = 9..32, P = 0, 5 classes, design C); the t rule moves BitZ's shape in {len(t_moved)} full-set "
          f"configurations (only its sites change); every admitted r1 with the t rule ({range_runs} runs, worst "
          f"2^{range_worst:.2f}); l = n: {l_eq_n[0]} configurations, every admitted r1 ({l_eq_n[1]} runs, worst "
          f"2^{l_eq_n[2]:.2f}); n_G drops by 1 for {len(moved)} design C configurations; spec quotes "
          f"{'checked' if quoted else 'SKIPPED'}")
    print("\n".join(rows))
    print(head)


if __name__ == "__main__":
    sys.exit(main())
