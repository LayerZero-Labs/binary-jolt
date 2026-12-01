#!/usr/bin/env python3
"""Independent recomputation of the T75 binary-source root arithmetic used by T79.

Every constant is recomputed from first principles with exact integers; nothing
is read from the Akita tree. The script asserts each bound the report relies on
and writes pcs_bounds.json next to itself.

Formulas follow specs/binary-source-checkpoint.md (Theorems 1-4) and
specs/binary-source-wide-root.md of the T75 head, which T79 re-proves.
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import json
import math
import os
import sys
from fractions import Fraction

P = 2**128 - 275          # Akita P128 field
Q = 14_253_409            # q24 root modulus
D_R = 648                 # degree of R = Z[Y]/(Y^648 - Y^324 + 1)
D_S = 162                 # degree of S = Z[Z]/(Z^162 + Z^81 + 1)
C = 256                   # commitment columns
W = 46                    # challenge support cap
GAMMA = 2 * W             # operator norm of multiplication by iota(c)
B_A = (Q - 1) // 2        # centered A entries
BT = 9_586_980            # malicious image window (8 balanced base-8 digits)
BZ = 2340                 # response magnitude, interval [-2340, 1755]
DELTA = 4095              # response interval diameter
RANK = 3


def log2_int(x):
    """log2 of a positive integer or Fraction, accurate for huge values."""
    x = Fraction(x)
    num, den = x.numerator, x.denominator
    shift = num.bit_length() - den.bit_length()
    # bring to a float-safe range
    scaled = Fraction(num, den) / Fraction(2) ** shift
    return shift + math.log2(float(scaled))


def ball_size(degree=D_S, weight=W):
    return sum(math.comb(degree, j) for j in range(weight + 1))


def pos_reach(d):
    return 3 * (8**d - 1) // 7      # positive reach of d balanced base-8 digits


def magnitude(d):
    return 4 * (8**d - 1) // 7      # magnitude of d balanced base-8 digits


def order_mod(a, m):
    k, x = 1, a % m
    while x != 1:
        x = (x * a) % m
        k += 1
    return k


def wide_columns(log_carriers):
    """wide-c-v1: C = clamp(N / 2^15, 256, 1024)."""
    return min(max(2**log_carriers // 2**15, 256), 1024)


def log2_binom_tail(slots, p, need):
    """log2 P[Binomial(slots, p) < need]."""
    lp = [math.lgamma(slots + 1) - math.lgamma(i + 1) - math.lgamma(slots - i + 1)
          + i * math.log(p) + (slots - i) * math.log(1 - p) for i in range(need)]
    mx = max(lp)
    return (mx + math.log(sum(math.exp(x - mx) for x in lp))) / math.log(2)


def geometry(log_carriers, C=C):
    N = 2**log_carriers
    M = N // C                     # scalar rows per column
    m = M // 4                     # ring rows (rank-four S-module view)
    g = max(0, int(math.log2(C)) - 8)
    # Theorem 2: residual, projection, exact lift
    LR = 972 * m * B_A * BZ + C * GAMMA * BT
    UJ = (Q - 1) * RANK * D_R * LR
    proj_exact = 2 * UJ < P
    # Theorem 4: parity carry depth and no-wrap
    Hpar = 162 * M * 4 + C * W * 4
    carry = (3 * Hpar) // 2
    depth = next(d for d in (9, 10) if pos_reach(d) >= carry) if pos_reach(10) >= carry else None
    parity_nowrap = 3 * Hpar + 2 * magnitude(depth) if depth else None
    # value carry: honest floor((3*162*C + 1)/2), depth least of 6, 7 holding it
    kval_honest = (3 * 162 * C * 1 + 1) // 2
    d_val = next(d for d in (6, 7) if pos_reach(d) >= kval_honest)
    kval_nowrap = 3 * 162 * C * 4 + 1 + 2 * magnitude(d_val)
    # completeness-only response cap
    # completeness: exact per-term reach 1 (wide-c-v1 note) -> Hoeffding over 46*C terms
    tail_log2 = math.log2(162 * M * 2) - (1755**2) / (2 * W * C) / math.log(2)
    slots = 4 * C + 1024
    exhaust = log2_binom_tail(slots, ball_size() / 2**137, C)
    fold_rate = Fraction(C, ball_size()) / 2**g
    return {
        "columns_C": C,
        "work_bits_g": g,
        "root_fold_rate_log2": log2_int(fold_rate),
        "root_fold_rate_le_2^-128": fold_rate <= Fraction(1, 2**128),
        "tape_bytes": 18 * slots,
        "tape_exhaustion_log2": exhaust,
        "response_tail_log2_per_attempt": tail_log2,
        "b_width": 243 * C,
        "d_width": -(-162 * C // 64),
        "value_carry_digits": d_val,
        "log_carriers": log_carriers,
        "binary_jolt_n": log_carriers - 1,
        "carriers": N,
        "scalar_rows_M": M,
        "ring_rows_m": m,
        "residual_LR": LR,
        "projection_UJ": UJ,
        "projection_bits": UJ.bit_length(),
        "projection_exact_lift_2UJ_lt_P": proj_exact,
        "projection_twelve_signed_bytes": UJ < 2**95,
        "parity_raw_Hpar": Hpar,
        "parity_honest_carry": carry,
        "parity_carry_digits": depth,
        "parity_positive_reach": pos_reach(depth) if depth else None,
        "parity_nowrap_bound": parity_nowrap,
        "parity_nowrap_lt_P": parity_nowrap is not None and parity_nowrap < P,
        "value_nowrap_bound": kval_nowrap,
        "value_honest_carry": kval_honest,
        "value_digits_fit": kval_honest <= pos_reach(d_val) and kval_nowrap < P,
        "field_switch_error_log2": log2_int(Fraction(7 + 2 * log_carriers, 2**162)),
    }


def rv64imac_instances(out_dir, certified):
    """RV64IMAC (specs/binary-jolt/rv64imac.md C8): no SIS instance is added or changed.

    The RV64IMAC CPU components (232 bits per cycle, ledger_rv64imac.CPU_COMPONENTS) only shrink G. For every configuration
    of the admitted range (17 <= n <= 24; l = 0 or 1 <= l <= n - 1; with a pair table L_MIN <= l, L_MIN <= l' <= n)
    the RV64IMAC carrier count is at most BitZ's, every RV64IMAC catalog row is one BitZ already uses at the same n, and it is
    one of the certified wide-c-v1 rows recomputed above."""
    sys.path.insert(0, out_dir)
    import ledger_rv64m
    import ledger_bitz
    import ledger_rv64imac
    used34, used35, moved = {}, {}, []
    for n in range(17, 25):
        for l in [0] + list(range(1, n)):
            for lp in [0] + (list(range(ledger_rv64m.L_MIN, n + 1)) if l >= ledger_rv64m.L_MIN else []):
                a = ledger_bitz.layout(n, l, lp)["log_carriers"]
                b = ledger_rv64imac.layout(n, l, lp)["log_carriers"]
                assert b <= a and (b == a or lp), (n, l, lp, a, b)
                used34.setdefault(n, set()).add(a)
                used35.setdefault(n, set()).add(b)
                if b != a:
                    moved.append((n, l, lp, a, b))
    for n in used35:
        assert used35[n] <= used34[n], (n, used35[n], used34[n])
        assert used35[n] <= certified, (n, used35[n])
    return dict(rows_per_n={n: sorted(used35[n]) for n in sorted(used35)},
                rows_per_n_bitz={n: sorted(used34[n]) for n in sorted(used34)},
                configurations_on_a_smaller_row=len(moved), moved=moved)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    M_ball = ball_size()
    fold_debit = Fraction(C, M_ball)
    # Theorem 1 facts
    ord2_243 = order_mod(2, 243)
    ordP_243 = order_mod(P, 243)
    norm_bound_ok = P**6 > 276**81
    radius = 4 * GAMMA * DELTA
    res = {
        "constants": {
            "P": P, "q": Q, "degree_R": D_R, "degree_S": D_S, "C": C, "w": W,
            "Gamma": GAMMA, "B_A": B_A, "BT": BT, "BZ": BZ, "Delta": DELTA, "rank": RANK,
        },
        "challenge_ball": {
            "size": M_ball,
            "log2_size": log2_int(M_ball),
            "fold_debit_I256_log2": log2_int(fold_debit),
            "fold_margin_bits": -128 - log2_int(fold_debit),
            "fold_rate_le_2^-128": fold_debit <= Fraction(1, 2**128),
            "direct_tape_slot_bits": 137,
            "direct_tape_accept_rate": float(Fraction(M_ball, 2**137)),
            "direct_tape_bytes_W256": 18 * (4 * 256 + 1024),
        },
        "units": {
            "ord_2_mod_243": ord2_243,
            "B_is_field": ord2_243 == 162,
            "ord_P_mod_243": ordP_243,
            "P6_gt_276^81": norm_bound_ok,
        },
        "comparison": {
            "radius_4GammaDelta": radius,
            "radius_lt_q": radius < Q,
            "agreement_bound": 2 * GAMMA + DELTA,
        },
        "projection_rows": {
            "rows": 7,
            "q_pow_minus7_log2": -7 * math.log2(Q),
        },
        "geometry": [geometry(k) for k in range(18, 27)],
        "geometry_wide_c_v1": [geometry(k, wide_columns(k)) for k in range(18, 27)],
    }
    # assertions
    assert res["units"]["B_is_field"] and ordP_243 == 6 and norm_bound_ok
    assert radius == 1_506_960 and radius < Q
    assert res["challenge_ball"]["fold_rate_le_2^-128"]
    for g in res["geometry"]:
        assert g["projection_exact_lift_2UJ_lt_P"], g
        assert g["projection_twelve_signed_bytes"], g
        assert g["parity_carry_digits"] in (9, 10), g
        assert g["parity_nowrap_lt_P"], g
        assert g["value_digits_fit"], g
    # spot values published in the T75 specs
    g22 = next(g for g in res["geometry"] if g["log_carriers"] == 22)
    assert g22["residual_LR"] == 66_394_525_036_769_280
    assert g22["projection_UJ"] == 1_839_701_006_388_918_996_628_930_560
    assert g22["parity_raw_Hpar"] == 10_663_936 and g22["parity_honest_carry"] == 15_995_904
    g26 = next(g for g in res["geometry"] if g["log_carriers"] == 26)
    assert g26["parity_honest_carry"] == 254_874_624 and g26["parity_carry_digits"] == 10
    assert g26["parity_nowrap_bound"] == 1_736_882_760, g26["parity_nowrap_bound"]
    wide = {g["log_carriers"]: g for g in res["geometry_wide_c_v1"]}
    for g in res["geometry_wide_c_v1"]:
        assert g["projection_exact_lift_2UJ_lt_P"] and g["projection_twelve_signed_bytes"], g
        assert g["parity_nowrap_lt_P"] and g["value_digits_fit"] and g["root_fold_rate_le_2^-128"], g
    # published wide-c-v1 values (akita-B-notes/geometry.md, t79-delta.md D1)
    assert [wide[k]["columns_C"] for k in (23, 24, 25, 26)] == [256, 512, 1024, 1024]
    assert wide[24]["parity_nowrap_bound"] == 217_375_304 and wide[24]["parity_carry_digits"] == 9
    assert wide[25]["parity_nowrap_bound"] == 217_657_928 and wide[25]["parity_carry_digits"] == 9
    assert wide[26]["parity_nowrap_bound"] == 1_355_100_744 and wide[26]["parity_carry_digits"] == 10
    assert wide[24]["value_nowrap_bound"] == 3_392_073 and wide[25]["value_nowrap_bound"] == 4_387_401
    assert wide[24]["value_carry_digits"] == 7 and wide[23]["value_carry_digits"] == 6
    assert wide[24]["residual_LR"] == 132_789_050_073_538_560
    assert wide[25]["residual_LR"] == 132_789_501_658_644_480
    assert wide[26]["residual_LR"] == 265_578_100_147_077_120
    assert [wide[k]["b_width"] for k in (24, 25)] == [124_416, 248_832]
    assert [wide[k]["d_width"] for k in (24, 25)] == [1_296, 2_592]
    res["rv64imac_instances"] = rv64imac_instances(out_dir, {g["log_carriers"] for g in res["geometry_wide_c_v1"]})
    path = os.path.join(out_dir, "pcs_bounds.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=2, default=str)
    print("ok", path)
    print("log2|S46| =", res["challenge_ball"]["log2_size"])
    print("fold margin bits =", res["challenge_ball"]["fold_margin_bits"])
    for g in res["geometry"] + res["geometry_wide_c_v1"]:
        print(g["log_carriers"], g["columns_C"], g["ring_rows_m"], g["work_bits_g"], g["parity_carry_digits"],
              g["value_carry_digits"], g["projection_bits"], g["parity_nowrap_bound"], g["value_nowrap_bound"],
              round(g["root_fold_rate_log2"], 3), round(g["tape_exhaustion_log2"], 1),
              round(g["response_tail_log2_per_attempt"], 1), round(g["field_switch_error_log2"], 3))


if __name__ == "__main__":
    sys.exit(main())
