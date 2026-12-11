#!/usr/bin/env python3
"""BitZ Method 2 Fiat-Shamir ledger (specs/nullstar/bitz.md M18): ledger_bitz.py with BitZ's Round 1 replaced by
Method 2 (BitZ Remark A.1; crates/magnetar/src/subprotocols/bitz/method2.rs) in the product relation (M9') and the
pair stage (M16).

Method 2 changes BitZ's sites as follows (everything else is ledger_bitz.py's, imported unchanged):
- no Round 1 seed: no mu', no grinding before it, no prime q', and no kappa_0 (the folds are sent as integers below
  2^(128 + t) and proven modulo 2^128 - 1 and modulo l1 = 2^t by two batches of grand products; by the CRT they are
  exact, so the reconstruction modulo p is exact: no fingerprinting error);
- zeta || eta (the root batch over both trees): loss s + 1, ground ceil(log2(s + 1)) bits;
- the GKR runs layers t - 1 .. 0 of the stacked tree of 2^(t + 1) rows: layer `level` has t - level + s rounds
  (loss 3, 2 bits; one more in-tree variable than Round 1's), then beta (loss 1);
- the t post-GKR rounds are Round 1's (the mixed images (1 + eta') A + eta' A' at the leaf point's top coordinate).
In the pair stage, layer 0's s column rounds carry loss 3 + 1 as in ledger_bitz.py (the operand and kind checks at
alpha_c); layer 0 has t in-tree rounds, ordered by bitz::gkr::layer_order for the stacked tree.

Self-checks (asserted): for every admitted r1 (12..=20, as integers and with the t rule) every site and every run of
every nonempty P class, n = 9..32, l = 1..n-1, and with a pair table for P in {full set, {MUL, MULHU}}, is within the
per-query target (exactly, per challenge set); no site is a seed (kappa_0 is absent); BitZ's sigma_L is
s + 1 + 3 (t (t + 1)/2 + t s) + 3t, i.e. Round 1's plus 3t + 1.

Output: ledger-bitz-method2.json.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ledger_bitz as lb  # noqa: E402

S_MAX, T_MAX = 13, 23    # bitz::Profile::S_MAX, T_MAX (the t rule)


def root_grind(s):
    """bitz::Params::zeta_grind under Method 2: ceil(log2(s + 1)) (grind_bits of the loss s + 1)."""
    return lb.rv64m.ceil_log2(s + 1)


def stacked_layer0_order(t, s):
    """bitz::gkr::layer_order at level 0 of the stacked tree (t + 1 rows): k_bit = 3 and
    J = clamp((t + 1) - 4 + s - MAT_LOG, 0, (t + 1) - 4) early row rounds, then the s column rounds, then the
    remaining row rounds (t in all)."""
    tt = t + 1
    early = 3 + min(max(tt - 4 + s - lb.MAT_LOG, 0), tt - 4)
    return early, s, tt - 1 - early


def bitz_method2_sites(lg, st, t, s, pairs=False):
    lg.add(st, "zeta || eta (root batch over both trees: s column variables and the tree selector)", s + 1, m=s + 1,
           b=root_grind(s), note="Method 2: after the fold message (F_c mod 2^128, then the high parts and l1-digits)")
    for level in range(t - 1, -1, -1):
        if pairs and level == 0 and s > 0:
            early, cols, late = stacked_layer0_order(t, s)
            lg.add(st, "GKR layer 0 row rounds (first)", 3, rounds=early, degree=3, b=2)
            lg.add(st, "GKR layer 0 column rounds (+1: the operand and kind checks at alpha_c)", 4, rounds=cols,
                   degree=3, b=2)
            lg.add(st, "GKR layer 0 row rounds (rest)", 3, rounds=late, degree=3, b=2)
        else:
            lg.add(st, f"GKR layer {level} rounds (stacked tree)", 3, rounds=t - level + s, degree=3, b=2)
        lg.add(st, f"GKR layer {level} beta", 1, b=0)
    if pairs:
        lg.add(st, "post-GKR rounds (+1: the operand and kind checks at beta)", 3, rounds=t, degree=2,
               b=lb.G_PAIR_POST)
    else:
        lg.add(st, "post-GKR rounds", 2, rounds=t, degree=2, b=1)


def mul_sites(lg, l, r1=lb.BITZ_R1, shape=None):
    """ledger_bitz.mul_sites with BitZ Method 2."""
    st = "M product: fpcheck"
    lg.add(st, "beta_1 and tau in F_p^l (one site)", l + 1, m=l + 1, field="Fp",
           note="l for tau (Schwartz-Zippel, degree l) + 1 for beta; after M-Spartan's final message")
    lg.add(st, "rounds (eq times A B - L and the parity row: degree 3)", 3, rounds=l, degree=3, field="Fp")
    lg.add(st, "rho_1..rho_5 (combination of the 6 input claims)", 1, m=5, field="Fp")
    t, s = shape or lb.bitz_shape(l, r1)
    bitz_method2_sites(lg, "M product: BitZ (Method 2)", t, s)


def pair_sites(lg, lp, r1=lb.BITZ_R1):
    """ledger_bitz.pair_sites with BitZ Method 2."""
    st = "M pairs: fpcheck"
    lg.add(st, "beta_1 and tau in F_p^(l'-1) (one site)", lp, m=lp, field="Fp",
           note="l' - 1 for tau + 1 for beta; after M9''s word values")
    lg.add(st, "rounds (eq times X Y - W and the parity row: degree 3)", 3, rounds=lp - 1, degree=3, field="Fp")
    lg.add(st, "rho_1..rho_5 (combination of the 6 input claims)", 1, m=5, field="Fp")
    t, s = lb.bitz_shape(lp - 1, r1)
    bitz_method2_sites(lg, "M pairs: BitZ (Method 2)", t, s, pairs=True)
    lg.add("M pairs: 2-to-1", "beta (claims at r||0 and r||1 to one at r||beta; run with DL-M1's gamma)", 1,
           b=lb.G_PAIR_BETA, note="after the four word values")


def bitz_loss(t, s):
    """BitZ's sigma_L under Method 2: zeta || eta s + 1, the GKR 3 (t (t + 1)/2 + t s), the betas t, the post-GKR
    rounds 2t."""
    return s + 1 + 3 * (t * (t + 1) // 2 + t * s) + 3 * t


def proof_elements_delta(t, s):
    """K words Method 2 sends minus Round 1's: the fold message 2^s + ceil(2^s / 2) against mu' (3) and 2^s, and 3t
    more GKR words (t more degree-3 rounds)."""
    return (2 ** s + -(-2 ** s // 2)) - (3 + 2 ** s) + 3 * t


def with_method2(fn):
    """Run fn with ledger_bitz's BitZ sites replaced by Method 2's, then restore them."""
    saved = lb.mul_sites, lb.pair_sites
    lb.mul_sites, lb.pair_sites = mul_sites, pair_sites
    try:
        return fn()
    finally:
        lb.mul_sites, lb.pair_sites = saved


def main():
    classes = {}
    for P in range(1, lb.FULL + 1):
        classes.setdefault(lb.rv64m.opset_signature(P), []).append(P)
    profiles = list(lb.R1_RANGE) + [lb.TRule(r1, S_MAX, T_MAX) for r1 in lb.R1_RANGE]
    checked, worst = with_method2(lambda: lb.check_profile_range(classes, profiles))

    # No seed anywhere; BitZ's sigma_L is Round 1's + 3t + 1 at every shape the product stage takes.
    def compare():
        rows = {}
        for n, l in [(22, 20), (24, 22), (28, 27), (30, 29)]:
            rule = lb.TRule(lb.BITZ_R1, S_MAX, T_MAX)
            m2 = lb.summary(lb.frontend_sites(n, l, P=lb.FULL, r1=rule))
            assert m2["kappa0_log2"] is None and m2["all_runs_within_target"], (n, l)
            t, s = lb.bitz_shape(l, rule)
            rows[f"{n},{l}"] = dict(t=t, s=s, sigma_L=m2["sigma_L"], interactive_error_log2=m2["interactive_error_log2"],
                                    max_run_rate_log2=m2["max_run_rate_log2"])
        return rows

    m2_rows = with_method2(compare)
    for key, row in m2_rows.items():
        n, l = map(int, key.split(","))
        rule = lb.TRule(lb.BITZ_R1, S_MAX, T_MAX)
        r1 = lb.summary(lb.frontend_sites(n, l, P=lb.FULL, r1=rule))
        t, s = row["t"], row["s"]
        assert bitz_loss(t, s) == lb.bitz_loss(t, s) + 3 * t + 1
        assert row["sigma_L"] == r1["sigma_L"] + 3 * t + 1, (n, l, row["sigma_L"], r1["sigma_L"])
        rp = lb.round1_params(t, t + s)
        row.update(round1=dict(sigma_L=r1["sigma_L"], kappa0_log2=r1["kappa0_log2"],
                               interactive_error_log2=r1["interactive_error_log2"], seed_grind_bits=rp["grind_bits"]),
                   proof_elements_delta=proof_elements_delta(t, s))
    out = dict(version="BitZ Method 2 (bitz.md M18) in M9' and M16 on top of ledger_bitz.py",
               target="per-query rate L_run/(|C| 2^gate) <= 2^-128 for every squeeze run",
               profiles="r1 in 12..=20, as BitZ's min(r1, log_bits) and with the t rule (S_MAX 13, T_MAX 23)",
               runs_checked=checked, worst_run_rate_log2=worst,
               bitz_sigma_L="s + 1 + 3 (t (t + 1)/2 + t s) + 3t (Round 1's + 3t + 1); no kappa_0, no seed grinding",
               full_set=m2_rows)
    with open(os.path.join(HERE, "ledger-bitz-method2.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"Method 2: {checked} runs within target (worst 2^{worst:.3f})")
    for key, row in m2_rows.items():
        print(f"(n, l) = ({key}): t = {row['t']}, s = {row['s']}: interactive 2^{row['interactive_error_log2']:.2f} "
              f"(Round 1: 2^{row['round1']['interactive_error_log2']:.2f}, kappa_0 2^{row['round1']['kappa0_log2']:.2f}, "
              f"seed {row['round1']['seed_grind_bits']} bits); sigma_L {row['sigma_L']} (Round 1 {row['round1']['sigma_L']}); "
              f"proof {row['proof_elements_delta']:+d} K words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
