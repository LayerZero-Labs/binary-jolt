#!/usr/bin/env python3
"""Fiat-Shamir ledger of the ML-DSA batch lane (specs/nullstar/mldsa.md V8; crates/magnetar/src/mldsa/).

Enumerates every challenge site of `batch::prove` (and `batch::verify`, which draws the same sites in the same order)
in transcript order, from the code:

  statement digest (initial state)
  -> W's commitment (pcs::commit: the backend's send_commitment, whose commit-time OOD site is the backend's)
  -> F2 lane (f2lane.rs): label; tau (m + b, K); m + b zerocheck rounds (degree 3); (A z, B z, C z) sent; gamma
     (degree 2); CALL_LOG reshape rounds (degree 2); W~ value sent
  -> Keccak GKR (keccak_gkr.rs): label; z (STATE_LOG + PERMS_LOG + b); top value sent; 24 layers, each:
     l1 chi-rounds (degree 3), (B, B1, B2) sent, alpha (degree 2), STATE_LOG wiring rounds (degree 2), value sent
  -> ExpandA filter (expand_filter.rs, V14): label; zeta (b + EPS + 13, K); R sent; SAMPLES_LOG + b filter rounds
     (degree 11); 10 values sent; xi (3); LOG_LOCAL A^ gather rounds and STATE_LOG + PERMS_LOG sample gather rounds
     (degree 2), each ending in a value sent
  -> prime lane (prime.rs, over F_p): label; beta || tau (1 + LOG_ROWS + b); LOG_ROWS + b rounds (cubic; the b call
     rounds priced at 4); the 15 input values sent; tau_lin || rho (one F_p site); LOG_LOCAL reshape rounds (reshape.rs,
     degree 2); v sent
  -> BitZ Round 1 (subprotocols/bitz, shape (t, s) = prime::Shape::bitz at r1 = 17): mu' sent; seed (kappa_0 grinding);
     folds sent; zeta (s); GKR layers t-1..0 (t - level - 1 + s rounds of degree 3, (L, R) sent, beta); t post-GKR
     rounds (degree 2); B~ sent
  -> statement point rho (batch.rs g_rho: STMT_LOG + b elements, K)
  -> W's batched opening (pcs.rs): label (points, values); gamma over the m = 9 claims (degree m - 1); max(n, 7)
     rounds (degree 2), n = CALL_LOG + b; w sent; then the backend's opening (its own sites: `Pcs::sites`, the
     backend's exported table at the slot's row, re-checked here through ledger_jolt.check_rows).

Rules (specs/nullstar/fiat-shamir.md, bitz.md M9'/M13'): a site of interactive loss L drawn uniformly from a set C,
with a b-bit grinding check before it, meets the per-query target iff L 2^128 <= |C| 2^b. |C| = 2^128 over
K = GF(2^128) and p = 2^128 - 2^32 + 22537 over F_p (rejection-sampled from K, crate::protocol::FpProver). A squeeze
run is a maximal sequence of sites with nothing absorbed between them (a b > 0 grinding check absorbs its nonce, a
0-bit one nothing); the ledger models the transcript as absorb/site events and checks every run L_run 2^128 <= |C| 2^gate.
BitZ's seed has loss ceil(2^128 kappa_0) (fresh stream) and is also checked at 9/8 of it (fixed good stream, M9').
The single-copy interactive error sum_K L / 2^128 + sum_Fp L / p + kappa_0 is reported, not gated.

The shape constants are read from the Rust sources at run time, from the parameter set's file (`mldsa/params44.rs` or
`mldsa/params87.rs`: CALL_LOG, PRIME_LOG = LOG_LOCAL, STMT_LOG, PERMS_LOG, K, L, the widths) and the shared sources
(STATE_LOG, B_MAX, the BitZ profile); LOG_ROWS = log2(256 K) and INPUTS = 2L + 7 are the code's formulas, pinned by
anchors like the grinding formulas (a change to one of them fails the run). The F2 circuit's padded row count 2^m is
not a source constant (`Circuit::log_rows` of the runtime-built circuit): it defaults to the set's "padded to 2^m"
figure of mldsa.md (V6.1 for ML-DSA-44, V13 for ML-DSA-87) and can be set with --m.

Usage: ledger_mldsa.py [--set 44|87] [--b 0,5,7,10,20] [--m M] [--call-log C] [--linked] [--census PATH]
Exit status 1 on any violation (a site or run above 2^-128 per query, a source anchor missing, a range check failing).
"""
if not __debug__:
    raise SystemExit("this script's checks are assert statements, which python -O removes: run it without -O")
import argparse
import math
import os
import re
import sys
from collections import namedtuple
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "crates", "magnetar", "src")
MLDSA = os.path.join(SRC, "mldsa")
BITZ = os.path.join(SRC, "subprotocols", "bitz")
sys.path.insert(0, HERE)
import ledger_bitz as lb  # noqa: E402  (round1_params, grind_fp: the BitZ ledger's own transcriptions)
import ledger_jolt as lj  # noqa: E402  (load_backends: the backends' exported site tables, every row checked)

K_LOG2 = 128
P = lb.P_FP
assert P == 2 ** 128 - 2 ** 32 + 22537


# ---------------------------------------------------------------------------------------------------------------------
# Source constants and anchors
# ---------------------------------------------------------------------------------------------------------------------

def read(path):
    with open(path) as f:
        return f.read()


def const(path, name, ty="usize"):
    m = re.search(rf"pub const {name}: {ty} = (\d+);", read(path))
    assert m, f"{name} not found in {path}"
    return int(m.group(1))


# (file, exact substring): the sites' grinding and shapes as the code has them. A missing anchor is a violation.
ANCHORS = [
    ("mldsa/batch.rs", "grind_bits((STMT_LOG + b) as u64)"),
    ("mldsa/batch.rs", "let rho = tr.challenges(STMT_LOG + b);"),
    ("mldsa/batch.rs", "let mut points = vec![f2c.point, prime_point(&pc.point), kc.out_point, kc.in_point];"),
    ("mldsa/batch.rs", "let kc = super::keccak_gkr::verify(tr, com, b)?;\n    let (fp, fv) = super::expand_filter::verify(tr, com, b)?;\n    let pc = prime::verify("),
    ("mldsa/batch.rs", "points.extend(fp);"),
    # The ExpandA filter (expand_filter.rs, V14).
    ("mldsa/expand_filter.rs", "(b + EPS + 8 + F_LOG) as u64"),
    ("mldsa/expand_filter.rs", "tr.check_grind(grind_bits(point_loss(b)))?;\n    let z = tr.challenges(8 + F_LOG + EPS + b);"),
    ("mldsa/expand_filter.rs", "pub const DEG: usize = 11;"),
    ("mldsa/expand_filter.rs", "let g = grind_bits(DEG as u64);\n    let mut claim = r_val;\n    let mut pt = Vec::with_capacity(lt + b);\n    for _ in 0..lt + b {\n        let (r, c) = verify_round(tr, claim, DEG, g)?;"),
    ("mldsa/expand_filter.rs", "let vals = tr.recv(10)?;"),
    ("mldsa/expand_filter.rs", "tr.check_grind(grind_bits(3))?;\n    let xi = tr.challenges(3);"),
    ("mldsa/expand_filter.rs", "let (px, u1, fin) = gather_verify(tr, PRIME_LOG, r_val)?;"),
    ("mldsa/expand_filter.rs", "let (kx, u2, fin) = gather_verify(tr, KECCAK_LOG, s_v)?;"),
    ("mldsa/expand_filter.rs", "    let g = grind_bits(2);\n    let mut pt = Vec::with_capacity(vars);\n    for _ in 0..vars {\n        let (r, c) = verify_round(tr, claim, 2, g)?;"),
    ("mldsa/expand_filter.rs", "pub const EPS: usize = ENTRIES.next_power_of_two().trailing_zeros() as usize;"),
    ("mldsa/f2.rs", "pub const SAMPLES_LOG: usize = SAMPLES.next_power_of_two().trailing_zeros() as usize;"),
    ("mldsa/batch.rs", "points.insert(2, statement_point(rho_y, rho_c));"),
    ("mldsa/pcs.rs", "grind_bits((m as u64 - 1).max(1))"),
    ("mldsa/pcs.rs", "fn round_grind() -> u32 {\n    grind_bits(2)\n}"),
    ("mldsa/pcs.rs", "self.n.max(LOG_PACK)"),
    ("mldsa/pcs.rs", "verify_rounds(tr, claim, d, 2, round_grind())"),
    ("mldsa/f2lane.rs", "fn g_tau(l: usize) -> u32 {\n    grind_bits(l as u64)\n}"),
    ("mldsa/f2lane.rs", "let m = circ.log_rows().max(6);"),
    ("mldsa/f2lane.rs", "let g3 = grind_bits(3);"),
    ("mldsa/f2lane.rs", "tr.check_grind(grind_bits(2))?;\n    let gamma = tr.challenge();"),
    ("mldsa/f2lane.rs", "let n = u.len().trailing_zeros() as usize;\n    let g = grind_bits(2);"),
    ("mldsa/keccak_gkr.rs", "let l1 = STATE_LOG + log + b;"),
    ("mldsa/keccak_gkr.rs", "for &(slot0, log) in &KECCAK_GKR[1..] {"),
    ("mldsa/keccak_gkr.rs", "KECCAK_ZERO.iter().map(|&(_, l)| 2 * (STATE_LOG + l + b) as u64).sum()"),
    ("mldsa/keccak_gkr.rs", "tr.check_grind(grind_bits(zero_loss(b)))?;"),
    ("mldsa/keccak_gkr.rs", "tr.check_grind(grind_bits(l1 as u64))?;"),
    ("mldsa/keccak_gkr.rs", "let (g3, g2) = (grind_bits(3), grind_bits(2));"),
    ("mldsa/keccak_gkr.rs", "for r in (0..24).rev() {"),
    ("mldsa/keccak_gkr.rs", "for _ in 0..STATE_LOG {"),
    ("mldsa/prime.rs", "grind_bits_fp(l as u64 + 1)"),
    ("mldsa/prime.rs", "grind_bits_fp(if v < LOG_ROWS { 3 } else { 4 })"),
    ("mldsa/prime.rs", "grind_bits_fp(LOG_ROWS as u64 + 1)"),
    ("mldsa/prime.rs", "tr.challenges_fp(1 + l)"),
    ("mldsa/prime.rs", "tr.challenges_fp(LOG_ROWS + INPUTS + families().len() - 1)"),
    ("mldsa/prime.rs", "let t = bitz::Profile { r1: self.r1 }.t_for(log_bits);"),
    ("mldsa/reshape.rs", "grind_bits_fp(2)"),
    ("mldsa/link.rs", "grind_bits((STMT_LOG + WORD_LOG + 2 * b) as u64)"),
    ("mldsa/link.rs", "let rho = tr.challenges(STMT_LOG + b + WORD_LOG);"),
    ("mldsa/link.rs", "tr.send(&[t, o]);"),
    ("mldsa/link.rs", "let to = tr.recv(2)?;"),
    ("mldsa/link.rs", "tr.label(jt::MLDSA_LANE_DIGEST);\n    let digest = tr.challenges(DIGEST_ELEMENTS);\n    let narg = tr.narg().to_vec();"),
    ("mldsa/link.rs", "tr.label(jt::MLDSA_LANE_DIGEST);\n    let digest = tr.challenges(DIGEST_ELEMENTS);\n    tr.finish()?;"),
    # The shape formulas the ledger restates (`constants`), and the set reaching the main transcript's fork.
    ("mldsa/prime.rs", "pub const LOG_LOCAL: usize = super::params::PRIME_LOG;"),
    ("mldsa/prime.rs", "pub const LOG_ROWS: usize = (K * N).trailing_zeros() as usize;"),
    ("mldsa/prime.rs", "pub const INPUTS: usize = 2 * L + 7;"),
    ("mldsa/prime.rs", "pub const B_MAX: usize = 39 - LOG_LOCAL;"),
    ("mldsa/f2.rs", "pub use super::params::{CALL_LOG, PERMS_LOG, PRIME_LOG, STMT_LOG};"),
    ("zkvm/prover/frontend.rs", "tr.label(jt::MLDSA_LANE_FORK);\n    tr.label(&lane.digest_bytes());"),
    ("mldsa/link.rs", "let w = [Claim { point: statement_point(rho_y, rho_c), value: vw }, Claim { point: statement_point(&yo, rho_c), value: o }];"),
    ("mldsa/link.rs", "let (points, values) = verify_lanes(tr, W_IN_MAIN, b, super::circuit::canonical())?;"),
    ("zkvm/columns.rs", "comps.push((Component::W, n_w));"),
    ("zkvm/prover/frontend.rs", "claims.push(Claim { poly: Poly::Committed(Component::W), point: w.point.clone(), value: w.value });"),
    # The prime lane's relations, which `prime_ranges` restates by hand: a change to either breaks the anchor, so the
    # restated ranges cannot drift from the code silently.
    ("mldsa/prime.rs", "let mut c0 = x[I_WH] + x[I_CH] * x[I_TH] - q * x[I_G] + q * fp(G_OFF);\n    for j in 0..L {\n        c0 -= x[I_AH + j] * x[I_ZH + j];\n    }\n    let c1 = x[I_W] - fp(2 * GAMMA2 as u64) * x[I_U] - x[I_R0] + fp(GAMMA2 as u64 - 1);"),
    ("mldsa/prime.rs", "Family { out: Grp::Zh, inputs: vec![(Grp::Ze, neg(&fwd))], cst: gamma1_rows, f: Grp::Fz, polys: L },\n        Family { out: Grp::Ch, inputs: vec![(Grp::Cp, fwd.clone()), (Grp::Cn, neg(&fwd))], cst: [0; N], f: Grp::Fc, polys: 1 },\n        Family { out: Grp::Th, inputs: vec![(Grp::T1, scaled(&fwd, 1 << D))], cst: [0; N], f: Grp::Ft, polys: K },\n        Family { out: Grp::W, inputs: vec![(Grp::Wh, inv_m)], cst: [0; N], f: Grp::Fw, polys: K },"),
    ("subprotocols/bitz/mod.rs", "grind_bits(self.s as u64)"),
    ("subprotocols/bitz/mod.rs", "Params { t, s, mat_log: gkr::MAT_LOG, post_grind: reduce::G_POST }"),
    ("subprotocols/bitz/mod.rs", "prime::round1_params(self.t, self.t + self.s, 128 - (Q - 1).leading_zeros())"),
    ("subprotocols/bitz/mod.rs", "log_bits.saturating_sub(Self::S_MAX).clamp(self.r1, Self::T_MAX).min(log_bits)"),
    ("subprotocols/bitz/gkr.rs", "pub const G_ROUND: u32 = 2;"),
    ("subprotocols/bitz/gkr.rs", "pub const G_BETA: u32 = 0;"),
    ("subprotocols/bitz/gkr.rs", "let y_vars = t - level - 1;"),
    ("subprotocols/bitz/reduce.rs", "pub const G_POST: u32 = 1;"),
]


def check_anchors():
    missing = [(f, a) for f, a in ANCHORS if a not in read(os.path.join(SRC, f))]
    return missing


def params_path(pset):
    return os.path.join(MLDSA, f"params{pset}.rs")


def params(pset, file=None):
    """The parameter set's integer constants (`pub const NAME: usize|u32 = <int>;`, and `1 << k`), plus GAMMA2's
    divisor; `file` names another parameter file of the set (the fixed-length variant's, params<set>m.rs)."""
    src = read(os.path.join(MLDSA, file) if file else params_path(pset))
    v = {n: int(x.replace("_", "")) for n, x in re.findall(r"pub const (\w+): (?:usize|u32|u8) = ([\d_]+);", src)}
    v.update({n: 1 << int(x) for n, x in re.findall(r"pub const (\w+): (?:usize|u32) = 1 << (\d+);", src)})
    v["GAMMA2"] = (v["Q"] - 1) // int(re.search(r"pub const GAMMA2: u32 = \(Q - 1\) / (\d+);", src).group(1))
    # The Keccak GKR's instances and zero blocks (V16): lists of (first slot, log2 slots).
    for name in ("KECCAK_GKR", "KECCAK_ZERO"):
        m = re.search(rf"pub const {name}: &\[\(usize, usize\)\] = &\[(.*?)\];", src)
        assert m, name
        v[name] = [(int(a), int(b)) for a, b in re.findall(r"\((\d+), (\d+)\)", m.group(1))]
    assert v["SET_ID"] == pset, (v["SET_ID"], pset)
    return v


def constants(pset=44, call_log=None, pfile=None):
    f2, pr = os.path.join(MLDSA, "f2.rs"), os.path.join(MLDSA, "prime.rs")
    bz = os.path.join(BITZ, "mod.rs")
    pv = params(pset, pfile)
    c = dict(
        SET=pset, CALL_LOG=pv["CALL_LOG"], STMT_LOG=pv["STMT_LOG"], STATE_LOG=const(f2, "STATE_LOG"),
        PERMS_LOG=pv["PERMS_LOG"], LOG_LOCAL=pv["PRIME_LOG"], LOG_ROWS=(256 * pv["K"]).bit_length() - 1,
        INPUTS=2 * pv["L"] + 7, S_MAX=const(bz, "S_MAX"), T_MAX=const(bz, "T_MAX"),
        LOG_PACK=int(re.search(r"const LOG_PACK: usize = (\d+);", read(os.path.join(MLDSA, "pcs.rs"))).group(1)),
        KECCAK_ROUNDS=24, KECCAK_GKR=pv["KECCAK_GKR"], KECCAK_ZERO=pv["KECCAK_ZERO"],
    )
    assert 1 << c["LOG_ROWS"] == 256 * pv["K"]
    m = re.search(r"pub const B_MAX: usize = (\d+) - LOG_LOCAL;", read(pr))
    assert m, "B_MAX"
    c["B_MAX"] = int(m.group(1)) - c["LOG_LOCAL"]
    m = re.search(r"pub const SHIPPED: Profile = Profile \{ r1: (\d+) \};", read(bz))
    c["R1"] = int(m.group(1))
    c["FAMILIES"] = read(pr).count("Family { out: Grp::")
    # batch.rs: [F2, prime, statement, Keccak out, Keccak in] + the filter's 4 (anchored), then the other GKR instances'
    # (out, in) and the zero claims, two per block (V16).
    c["CLAIMS"] = 9 + 2 * (len(c["KECCAK_GKR"]) - 1) + 2 * len(c["KECCAK_ZERO"])
    # The ExpandA filter (V14): SAMPLES_LOG = log2 of the padded 280 K L samples, EPS = log2 of the padded K L entries.
    kl = pv["K"] * pv["L"]
    c["SAMPLES_LOG"] = (kl * 56 * pv["EXPANDA_BLOCKS"] - 1).bit_length()
    c["EPS"] = (kl - 1).bit_length()
    c["FILTER_DEG"] = 11
    # Linked mode (link.rs): rho_nu's WORD_LOG coordinates and the digest's elements (jt::M_LANE_ELEMENTS).
    c["WORD_LOG"] = const(os.path.join(MLDSA, "link.rs"), "WORD_LOG")
    c["DIGEST"] = int(re.search(r"pub const M_LANE_ELEMENTS: usize = (\d+);", read(os.path.join(SRC, "protocol.rs"))).group(1))
    if call_log is not None:
        c["CALL_LOG"] = call_log
    return c


def default_m(pset=44):
    spec = read(os.path.join(ROOT, "specs", "nullstar", "mldsa.md"))
    if pset == 44:
        m = re.search(r"rows per call, padded to 2\^(\d+)", spec)
    else:
        m = re.search(rf"ML-DSA-{pset} F2 circuit has\s+[\d,]+\s+rows\s+per\s+call,\s+padded\s+to\s+2\^(\d+)", spec)
    assert m, f"no 'padded to 2^m' figure for ML-DSA-{pset} in mldsa.md"
    return int(m.group(1))


# ---------------------------------------------------------------------------------------------------------------------
# Grinding rules (the code's)
# ---------------------------------------------------------------------------------------------------------------------

def grind_k(loss):
    """protocol::grind_bits = grind_bits_for_loss(L, 2^128, 128): the least b with L <= 2^b."""
    return max(0, (loss - 1).bit_length())


grind_fp = lb.grind_fp    # fpcheck::field::grind_bits_fp: the least b with p 2^b >= L 2^128


def card(field):
    return P if field == "Fp" else 1 << K_LOG2


def meets(loss, gate, field):
    return loss << K_LOG2 <= card(field) << gate


def rate_log2(loss, gate, field):
    return math.log2(loss) - math.log2(card(field)) - gate


def t_rule(log_bits, r1, s_max, t_max):
    return min(log_bits, min(max(log_bits - s_max, r1), t_max)) if log_bits >= s_max else min(log_bits, r1)


# ---------------------------------------------------------------------------------------------------------------------
# The transcript
# ---------------------------------------------------------------------------------------------------------------------

# elements: the challenges drawn at once; degree: a sumcheck round's (its message is `degree` words), else None.
Site = namedtuple("Site", "stage name field loss grind kind why elements degree", defaults=(1, None))
ABSORB = "absorb"


def transcript(c, b, m, linked=False):
    """[(ABSORB, what) | Site] in batch::prove's order (linked: link::prove's on the lane instance, V12.5). Losses are
    justified in `why`; grinding is the code's."""
    ev = []
    A = lambda what: ev.append((ABSORB, what))  # noqa: E731
    S = lambda *a: ev.append(Site(*a))           # noqa: E731
    C, n = c["CALL_LOG"], c["CALL_LOG"] + b

    if linked:
        A("the lane instance's seed sigma_V (jt::mldsa_lane_prover; the main transcript's fork, which binds b)")
    else:
        A("statement digest (jt::prover initial state)")
    if not linked:
        A("W's commitment and the backend's commit-time exchange (its OOD site is in the backend's table)")

    # F2 lane (f2lane.rs).
    l = m + b
    A("F2 lane label: commitment, CALL_LOG, m, b")
    S("F2 lane", f"tau ({l} elements)", "K", l, grind_k(l), "site",
      "sum_x eq(tau, x) (A z . B z + C z)(x) is multilinear in tau's m + b coordinates and nonzero if a row fails", l)
    for j in range(l):
        A("round message (c0, c2, c3)")
        S("F2 lane", "zerocheck round (degree 3)", "K", 3, grind_k(3), "site", "eq (1) x (a b + c) (2): degree 3", 1, 3)
    A("(A z)~(r), (B z)~(r), (C z)~(r)")
    S("F2 lane", "gamma", "K", 2, grind_k(2), "site", "a + gamma b + gamma^2 c: degree 2 in gamma")
    for j in range(C):
        A("reshape message (c0, c2)")
        S("F2 lane", "reshape round (degree 2)", "K", 2, grind_k(2), "site", "u(x) Wc(x): degree 2", 1, 2)
    A("Wc~(r*) (the F2 claim on W)")

    # Keccak GKR (keccak_gkr.rs): one data-parallel GKR per instance (V16), then the zero claims.
    for slot0, log in c["KECCAK_GKR"]:
        l1 = c["STATE_LOG"] + log + b
        A(f"Keccak GKR label (slots {slot0}..{slot0 + (1 << log)}): commitment, STATE_LOG, log, b")
        S("Keccak GKR", f"z ({l1} elements)", "K", l1, grind_k(l1), "site",
          "W_out~ - V_24~ (V_24 = Keccak-f of W_in) is multilinear in l1 coordinates, nonzero if a slot is wrong", l1)
        A("out value W_out~(z)")
        for r in range(c["KECCAK_ROUNDS"]):
            for j in range(l1):
                if j:
                    A("chi round message")
                else:
                    A("chi round message (first round of the layer)")
                S("Keccak GKR", "chi-sumcheck round (degree 3)", "K", 3, grind_k(3), "site", "eq (1) x (B + B2 + B1 B2) (2)", 1, 3)
            A("B~, B1~, B2~ at (r_g, r_c)")
            S("Keccak GKR", "alpha", "K", 2, grind_k(2), "site", "b0 + alpha b1 + alpha^2 b2: degree 2 in alpha")
            for j in range(c["STATE_LOG"]):
                A("wiring round message")
                S("Keccak GKR", "wiring round (degree 2)", "K", 2, grind_k(2), "site", "w(y) V_r~(y, r_c): degree 2", 1, 2)
            A("V_r~(r_y, r_c)")
    if c["KECCAK_ZERO"]:
        zl = sum(2 * (c["STATE_LOG"] + log + b) for _, log in c["KECCAK_ZERO"])
        zn = c["STATE_LOG"] + max(log for _, log in c["KECCAK_ZERO"]) + b
        A("zero-slots label")
        S("Keccak GKR", f"zero-slot point ({zn} elements)", "K", zl, grind_k(zl), "site",
          "each unused block of both regions is multilinear in its STATE_LOG + log + b coordinates, nonzero if a bit is: summed", zn)

    # ExpandA filter (expand_filter.rs, V14).
    pl = b + c["EPS"] + 13
    A("ExpandA filter label: commitment, SAMPLES_LOG, EPS, b")
    S("ExpandA filter", f"zeta ({pl} elements)", "K", pl, grind_k(pl), "site",
      "Delta (A^ minus the filter sum) is multilinear in (zeta_c, zeta_e, zeta_m, zeta_f): b + EPS + 8 + 5 variables", pl)
    A("R (the A^ side's sum)")
    for j in range(c["SAMPLES_LOG"] + b):
        A("filter round message")
        S("ExpandA filter", "filter round (degree 11)", "K", c["FILTER_DEG"], grind_k(c["FILTER_DEG"]), "site",
          "w a prod_i(1 + zeta_i + A_i) S: degree 11", 1, c["FILTER_DEG"])
    A("a~, A_0~..A_7~, S~")
    S("ExpandA filter", "xi (3 elements)", "K", 3, grind_k(3), "site",
      "the rank block's 8 columns combined: multilinear in xi's 3 coordinates", 3)
    for j in range(c["LOG_LOCAL"]):
        A("A^ gather message")
        S("ExpandA filter", "A^ gather round (degree 2)", "K", 2, grind_k(2), "site", "Phi(x) W(x, zeta_c): degree 2", 1, 2)
    A("u1 = W~(r_x, zeta_c)")
    for j in range(c["STATE_LOG"] + c["PERMS_LOG"]):
        A("sample gather message")
        S("ExpandA filter", "sample gather round (degree 2)", "K", 2, grind_k(2), "site", "Psi(x) W(x, r_c): degree 2", 1, 2)
    A("u2 = W~(r_x', r_c)")

    # Prime lane (prime.rs), over F_p.
    lr = c["LOG_ROWS"] + b
    A("prime lane label: commitment, LOG_LOCAL, b, r1, t, s, method")
    S("prime lane", f"beta || tau ({1 + lr} elements)", "Fp", lr + 1, grind_fp(lr + 1), "site",
      "the zerocheck is multilinear in tau's LOG_ROWS + b coordinates (degree LOG_ROWS + b), times c0 + beta c1 (+1)", lr + 1)
    for v in range(lr):
        A("round message (s(0), s(2), s(3))")
        if v < c["LOG_ROWS"]:
            S("prime lane", "zerocheck row round (degree 3)", "Fp", 3, grind_fp(3), "site",
              "eq (1) x constraint (2): degree 3", 1, 3)
        else:
            S("prime lane", "zerocheck call round (degree 3, +1)", "Fp", 4, grind_fp(4), "site",
              "degree 3, plus the linear families' Schwartz-Zippel term in r_call (multilinear, 1 per call variable)", 1, 3)
    A(f"the {c['INPUTS']} input values at r")
    nlin = c["LOG_ROWS"] + c["INPUTS"] + c["FAMILIES"] - 1
    S("prime lane", f"tau_lin || rho ({nlin} elements)", "Fp", c["LOG_ROWS"] + 1, grind_fp(c["LOG_ROWS"] + 1), "site",
      "families at eq(tau_lin, (k, p)): degree LOG_ROWS in tau_lin; the claims combined linearly in rho (rho_0 = 1): +1", nlin)
    for v in range(c["LOG_LOCAL"]):
        A("reshape message (s(0), s(2))")
        S("prime lane", "reshape round (degree 2)", "Fp", 2, grind_fp(2), "site", "u1(x) Wc(x): degree 2", 1, 2)
    A("v = W~_p(r* || r_call)")

    # BitZ Round 1 (subprotocols/bitz), shape prime::Shape::bitz.
    log_bits = c["LOG_LOCAL"] + b
    t = t_rule(log_bits, c["R1"], c["S_MAX"], c["T_MAX"])
    s = log_bits - t
    r1 = lb.round1_params(t, t + s)
    A("mu' (3 K words)")
    S("BitZ", f"Round 1 seed (q' in [2^{r1['a']}, 2^{r1['b']}))", "K", math.ceil(2.0 ** (128.0 + r1["log2_kappa0"])),
      r1["grind_bits"], "seed", f"ceil(2^128 kappa_0), kappa_0 = 2^{r1['log2_kappa0']:.3f} (fresh stream; bitz.md M9')")
    A(f"folds (2^{s} K words)")
    if s:
        S("BitZ", f"zeta ({s} elements)", "K", s, grind_k(s), "site",
          "sum_c eq(zeta, c) (R(c) - G(c)) is multilinear in zeta's s coordinates", s)
    for level in range(t - 1, -1, -1):
        rounds = (t - level - 1) + s
        for j in range(rounds):
            A("GKR round message")
            S("BitZ", "GKR layer round (degree 3)", "K", 3, 2, "site", "eq (1) x V(0, x) V(1, x) (2): degree 3 (G_ROUND)", 1, 3)
        A("(V(0, r), V(1, r))")
        S("BitZ", "GKR beta", "K", 1, 0, "site", "L + beta (R - L): degree 1 (G_BETA)")
    for j in range(t):
        A("post-GKR round message")
        S("BitZ", "post-GKR round (degree 2)", "K", 2, 1, "site", "w(b) B(b): degree 2 (G_POST)", 1, 2)
    A("B~(beta || alpha_c) (the prime claim on W)")

    if linked:
        # The link (link.rs, V12.2-V12.3): rho = (rho_y, rho_c) || rho_nu, then (t, o) sent, then the lane's digest.
        k = c["STMT_LOG"] + b + c["WORD_LOG"]
        loss = c["STMT_LOG"] + c["WORD_LOG"] + 2 * b
        S("link", f"rho || rho_nu ({k} elements)", "K", loss, grind_k(loss), "site",
          "two Schwartz-Zippel events: W's statement region minus (T + [y = y_out] out) is multilinear in "
          "STMT_LOG + b coordinates; U's 2^b words minus the verdicts, in WORD_LOG + b", k)
        A("t = T~(rho_y, rho_c), o = W~_stmt(y_out, rho_c)")
        S("link", f"delta_V digest ({c['DIGEST']} elements)", "K", 0, 0, "digest",
          "the lane's last draw: no bad event (sent on main at the join)", c["DIGEST"])
        # W is G's component W: its six claims go to Mosaic on main (main_rows), not to an opening on the lane.
        return ev, dict(t=t, s=s, r1=r1, l=l, l1=l1, lr=lr, n=n, d=0)
    else:
        # Statement point (batch.rs).
        k = c["STMT_LOG"] + b
        S("statement", f"rho ({k} elements)", "K", k, grind_k(k), "site",
          "W's statement region minus the statement's bits is multilinear in STMT_LOG + b coordinates", k)
        mc = c["CLAIMS"]

    # W's batched opening (pcs.rs).
    d = max(n, c["LOG_PACK"])
    A("opening label: n, m, the points and the values")
    if mc > 1:
        S("W opening", f"gamma ({mc} claims)", "K", mc - 1, grind_k(max(mc - 1, 1)), "site",
          "sum_k gamma^k (v_k - W~(p_k)): degree m - 1 in gamma")
    for j in range(d):
        A("round message (c0, c2)")
        S("W opening", "batching round (degree 2)", "K", 2, grind_k(2), "site", "E(x) W(x): degree 2", 1, 2)
    A("w = W~(r); then the backend's opening (its sites: the backend's table)")
    return ev, dict(t=t, s=s, r1=r1, l=l, l1=l1, lr=lr, n=n, d=d)


def main_rows(c, b):
    """The lane's sites on the main transcript (linked mode; e2e's test of the lane's footprint pins them against the
    implemented verifier): sigma_V, and the two Mosaic alphas that gain coefficients (independent coefficients: loss 1
    for any count, as ledger_jolt's). W is G's component W, so its six claims join Mosaic's on G; a W that grows n_G
    adds Mosaic rounds of ledger_jolt's existing site, priced there per n_G."""
    return [
        Site("main: fork", f"sigma_V ({c['DIGEST']} elements)", "K", 0, 0, "fork",
             "the lane's seed, after the fork label and b: no bad event", c["DIGEST"]),
        Site("main: 7.2 Mosaic", f"alpha (+{c['CLAIMS'] + 2} coefficients: U's claim and W's {c['CLAIMS'] + 1}; delta_V before it)",
             "K", 1, 0, "site", "independent coefficients: one Schwartz-Zippel event, loss 1 for any count (ledger_jolt)"),
        Site("main: 7.4 trusted-advice slot Mosaic", "alpha (+1 coefficient: t)", "K", 1, 0, "site",
             "independent coefficients: loss 1 for any count (ledger_jolt)"),
    ]


def squeeze_runs(ev):
    """Maximal runs of sites with nothing absorbed between them; a site with b > 0 starts a run (its nonce is absorbed)."""
    runs, cur, absorbed = [], None, True
    for e in ev:
        if isinstance(e, tuple) and e[0] == ABSORB and not isinstance(e, Site):
            absorbed = True
            continue
        if absorbed or e.grind > 0 or cur is None:
            cur = [e]
            runs.append(cur)
        else:
            cur.append(e)
        absorbed = False
    return runs


def closed_forms(c, b, m, sh, linked=False):
    """sum L over K (without kappa_0) and over F_p, in closed form, re-derived independently of the enumeration."""
    C, S, Pm = c["CALL_LOG"], c["STATE_LOG"], c["PERMS_LOG"]
    t, s = sh["t"], sh["s"]
    lam = s + 3 * (t * (t - 1) // 2 + t * s) + t + 2 * t        # zeta, GKR rounds, betas, post-GKR
    k = ((m + b) + 3 * (m + b) + 2 + 2 * C                        # F2 lane
         + sum((S + lg + b) + c["KECCAK_ROUNDS"] * (3 * (S + lg + b) + 2 + 2 * S) for _, lg in c["KECCAK_GKR"])
         + (sum(2 * (S + lg + b) for _, lg in c["KECCAK_ZERO"]) if c["KECCAK_ZERO"] else 0)
         + lam
         + (b + c["EPS"] + 13) + c["FILTER_DEG"] * (c["SAMPLES_LOG"] + b) + 3 + 2 * c["LOG_LOCAL"] + 2 * (S + Pm)
         + ((c["STMT_LOG"] + c["WORD_LOG"] + 2 * b) if linked
            else (c["STMT_LOG"] + b) + (c["CLAIMS"] - 1) + 2 * max(C + b, c["LOG_PACK"])))
    lr = c["LOG_ROWS"]
    fp = (lr + b + 1) + 3 * lr + 4 * b + (lr + 1) + 2 * c["LOG_LOCAL"]
    return k, fp


# ---------------------------------------------------------------------------------------------------------------------
# Prime-lane integer ranges (mldsa.md V8: every relation's range below p/2; prime.rs ranges_fit, re-derived)
# ---------------------------------------------------------------------------------------------------------------------

def prime_ranges(pset=44):
    pv = params(pset)
    Q, N, L, K = pv["Q"], pv["N"], pv["L"], pv["K"]
    G2 = pv["GAMMA2"]
    src = read(os.path.join(MLDSA, "prime.rs"))
    body = re.search(r"const SHAPE: \[\(usize, usize\); GROUPS\] = \[(.*?)\];", src, re.S).group(1)
    pairs = re.findall(r"\(([^,()]+),\s*([A-Z0-9_ +]+)\)", body)
    names = ["Ze", "T1", "Cp", "Cn", "Ah", "Zh", "Ch", "Th", "Wh", "W", "Fz", "Fc", "Ft", "Fw", "G", "U", "R0"]
    assert len(pairs) == len(names), pairs
    names_env = {k: pv[k] for k in ("Z_BITS", "U_BITS", "R0_BITS")}
    width = {g: eval(w, {}, names_env) for g, (_, w) in zip(names, pairs)}   # noqa: S307  (integer sums from the source)
    g_off = 1 << int(re.search(r"pub const G_OFF: u64 = 1 << (\d+);", src).group(1))
    wmax = lambda g: (1 << width[g]) - 1   # noqa: E731
    pointwise = wmax("Wh") + L * wmax("Ah") * wmax("Zh") + wmax("Ch") * wmax("Th") + Q * (wmax("G") + g_off)
    decompose = wmax("W") + 2 * G2 * wmax("U") + wmax("R0") + G2
    # families(): (out, inputs, quotient)
    fams = [("Zh", ["Ze"], "Fz"), ("Ch", ["Cp", "Cn"], "Fc"), ("Th", ["T1"], "Ft"), ("W", ["Wh"], "Fw")]
    for out, ins, f in fams:   # Family::f_width
        assert width[f] == max(width[g] for g in ins) + 9 + (len(ins) - 1).bit_length(), f
    fam = max(wmax(o) + Q + sum(N * (Q - 1) * wmax(g) for g in ins) + Q * (wmax(f) + 1) for o, ins, f in fams)
    out = dict(pointwise=pointwise, decompose=decompose, families=fam)
    return {k: (v, v < P // 2) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------

BACKEND_ROWS = ("whir-r2", "flock-slim", "flock-fast")   # batch.rs bench: DefaultHash (WHIR 1/4), flock slim and fast


def ledger(c, b, m, backends, linked=False):
    ev, sh = transcript(c, b, m, linked)
    sites = [e for e in ev if isinstance(e, Site)]
    runs = squeeze_runs(ev)
    violations = []
    for x in sites:
        if not meets(x.loss, x.grind, x.field):
            violations.append(f"b={b}: site {x.stage} / {x.name}: L = {x.loss}, b = {x.grind} over {x.field}")
        if x.kind == "seed" and not 9 * x.loss <= 8 << x.grind:
            violations.append(f"b={b}: BitZ seed at 9/8 kappa_0 above 2^-128 (L = {x.loss}, b = {x.grind})")
    multi = [r for r in runs if len(r) > 1]
    for r in multi:
        if len({x.field for x in r}) != 1 or not meets(sum(x.loss for x in r), r[0].grind, r[0].field):
            violations.append(f"b={b}: run {[x.name for x in r]} above 2^-128")
    sum_k = sum(x.loss for x in sites if x.field == "K" and x.kind != "seed")
    sum_fp = sum(x.loss for x in sites if x.field == "Fp")
    kappa0 = 2.0 ** sh["r1"]["log2_kappa0"]
    ck, cfp = closed_forms(c, b, m, sh, linked)
    assert (sum_k, sum_fp) == (ck, cfp), (b, sum_k, ck, sum_fp, cfp)
    frontend = Fraction(sum_k, 1 << K_LOG2) + Fraction(sum_fp, P)
    total = float(frontend) + kappa0
    # Aggregate rows in transcript order.
    rows, order = {}, []
    for x in sites:
        key = (x.stage, x.name, x.field, x.loss, x.grind)
        if key not in rows:
            rows[key] = dict(site=x, count=0)
            order.append(key)
        rows[key]["count"] += 1
    # The backend's own sites: its exported row at W's slot (log carriers >= n - 7, at least the smallest certified).
    log_c = max(sh["n"] - c["LOG_PACK"], 0)
    be = {}
    for name in ([] if linked else BACKEND_ROWS):
        tab = backends[name]["trace"]
        cand = [lg for lg in sorted(tab) if lg >= log_c]
        be[name] = None if not cand else dict(log=cand[0], **tab[cand[0]])
    main = main_rows(c, b) if linked else []
    for x in main:
        if not meets(max(x.loss, 0), x.grind, x.field):
            violations.append(f"b={b}: main site {x.stage} / {x.name}: L = {x.loss}, b = {x.grind}")
    return dict(b=b, m=m, sh=sh, ev=ev, main=main, rows=[rows[k] for k in order], runs=len(runs), multi=multi, sites=len(sites),
                sum_k=sum_k, sum_fp=sum_fp, kappa0=kappa0, frontend=frontend, total=total, backends=be,
                violations=violations)


def fmt_rate(x):
    return f"2^{rate_log2(x.loss, x.grind, x.field):.2f}"


CENSUS_SCHEMA = ("ledger-mldsa-census/1: per case (b, m, linked) the lane instance's challenge sites in transcript order, "
                 "W's commitment exchange and the backend's opening excluded (the backend's table): index, stage, role, "
                 "field, kind, elements, multiplicity (consecutive equal draws), loss per draw, degree (a sumcheck "
                 "round's: its message is degree words), grind_bits, fresh (a message or a nonce absorbed before each "
                 "draw), runs = [first, last]; then sigma_l (sum of losses over K without the seed) and sigma_l_fp")


def census_case(c, b, m, linked):
    """The census of one case in the zkVM census's site schema (zkvm::prover::sites::Site), for the live recording of
    the lane's verifier (mldsa::link::record_draws)."""
    ev, _ = transcript(c, b, m, linked)
    draws, absorbed = [], True
    for e in ev:
        if not isinstance(e, Site):
            absorbed = True
            continue
        draws.append((e, absorbed or e.grind > 0))
        absorbed = False
    sites, run = [], -1
    for e, fresh in draws:
        if fresh or run < 0:
            run += 1
        key = (e.stage, e.name, e.field, e.loss, e.grind, e.elements, e.degree, fresh, e.kind)
        if sites and sites[-1]["_key"] == key:
            sites[-1]["multiplicity"] += 1
            sites[-1]["runs"][1] = run
            continue
        sites.append(dict(_key=key, index=len(sites), stage=e.stage, role=e.name, field=e.field, kind=e.kind,
                          elements=e.elements, multiplicity=1, loss=e.loss, degree=e.degree, round_message_words=None,
                          grind_bits=e.grind, fresh=fresh, runs=[run, run]))
    for x in sites:
        del x["_key"]
    sigma_k = sum(e.loss for e, _ in draws if e.field == "K" and e.kind != "seed")
    sigma_fp = sum(e.loss for e, _ in draws if e.field == "Fp")
    return dict(b=b, m=m, linked=linked, draws=len(draws), sigma_l=sigma_k, sigma_l_fp=sigma_fp, sites=sites)


def print_ledger(r, out):
    sh = r["sh"]
    out(f"\n### b = {r['b']} (2^{r['b']} calls), m = {r['m']}, n = {sh['n']}, BitZ (t, s) = ({sh['t']}, {sh['s']})\n")
    out("| Stage | Site | Set | Count | Loss L | b | Rate per query | Margin (bits) |")
    out("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in r["rows"]:
        x = row["site"]
        loss = f"2^{math.log2(x.loss):.2f}" if x.kind == "seed" else str(x.loss)
        if x.loss == 0:
            out(f"| {x.stage} | {x.name} | {x.field} | {row['count']} | 0 | {x.grind} | no bad event | |")
            continue
        rl = rate_log2(x.loss, x.grind, x.field)
        out(f"| {x.stage} | {x.name} | {x.field} | {row['count']} | {loss} | {x.grind} | 2^{rl:.3f} | {-128 - rl:.3f} |")
    seen = set()
    for x in r.get("main", []):
        if (x.stage, x.name) in seen:
            continue
        seen.add((x.stage, x.name))
        count = sum(1 for y in r["main"] if (y.stage, y.name) == (x.stage, x.name))
        if x.loss == 0:
            out(f"| {x.stage} | {x.name} | {x.field} | {count} | 0 | {x.grind} | no bad event | |")
        else:
            rl = rate_log2(x.loss, x.grind, x.field)
            out(f"| {x.stage} | {x.name} | {x.field} | {count} | {x.loss} | {x.grind} | 2^{rl:.3f} | {-128 - rl:.3f} |")
    if r.get("main"):
        out("| PCS backend | W is G's component W: opened with the trace in the main proof's opening "
            "(the main layout's rows, ledger_jolt) | | | | | | |")
    for name, be in r["backends"].items():
        if be is None:
            out(f"| PCS backend | {name}: no certified row for 2^{sh['n']} bits (the committer refuses) | | | | | | |")
        else:
            out(f"| PCS backend | {name} row 2^{be['log']} carriers: {be['site_count']} sites, {be['run_count']} runs "
                f"(exported table, re-checked) | | | interactive 2^{be['interactive_error_log2']:.2f} | | "
                f"weakest run margin {be['min_run_margin_bits']:.3f} | site margin {be['min_margin_bits']:.3f} |")
    out("")
    out(f"Sites {r['sites']}, squeeze runs {r['runs']} (multi-site: {len(r['multi'])}). "
        f"sum L over K (without kappa_0) = {r['sum_k']}, over F_p = {r['sum_fp']}; "
        f"kappa_0 = 2^{math.log2(r['kappa0']):.3f}.")
    out(f"Single-copy interactive error (lane, without the backend): sum_K L/2^128 + sum_Fp L/p = "
        f"2^{math.log2(float(r['frontend'])):.3f}; with kappa_0: 2^{math.log2(r['total']):.3f}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="44", choices=("44", "87", "44m", "87m"),
                    help="the ML-DSA parameter set (mldsa/params<set>.rs); 44m and 87m are the fixed-length message variant "
                         "(V17), analysed from its own parameter file (the message hash adds Keccak permutations and F2 rows; ML-DSA-44's variant also has 8192-byte records)")
    ap.add_argument("--b", default="0,5,7,10,20", help="comma list of log2 call counts")
    ap.add_argument("--m", type=int, default=None, help="log2 of the F2 circuit's padded rows (default: mldsa.md V6.1)")
    ap.add_argument("--call-log", type=int, default=None, help="override f2.rs CALL_LOG")
    ap.add_argument("--linked", action="store_true", help="linked mode (mldsa.md V12): the lane instance of the zkVM proof")
    ap.add_argument("--census", default=None, help="also write the linked lane's census (JSON) for these b to this path")
    args = ap.parse_args()
    lines = []
    out = lambda s="": (print(s), lines.append(s))   # noqa: E731
    violations = [f"source anchor missing in {f}: {a!r}" for f, a in check_anchors()]
    variant = args.set.endswith("m")
    if variant:
        # The variant's parameter file must differ from its set's only in MSG_BYTES and the labels.
        base, var = params(int(args.set[:-1])), params(int(args.set[:-1]), f"params{args.set}.rs")
        diff = {k for k in set(base) | set(var) if base.get(k) != var.get(k)}
        assert diff <= {"MSG_BYTES", "STMT_LOG"}, f"params{args.set}.rs differs from its set's in {sorted(diff)}"
    pfile = f"params{args.set}.rs" if variant else None
    args.set = int(args.set.rstrip("m"))
    c = constants(args.set, args.call_log, pfile)
    m = args.m if args.m is not None else default_m(args.set)
    bs = [int(x) for x in args.b.split(",")]
    mode = "linked mode (V12), the lane instance" if args.linked else "standalone batch"
    out(f"# ML-DSA-{args.set} batch lane, {mode}: Fiat-Shamir ledger (generated by ledger_mldsa.py --set {args.set})\n")
    out("Constants read from the sources: " + ", ".join(f"{k} = {v}" for k, v in c.items()) + f"; m = {m}.")
    for name, (v, ok) in prime_ranges(args.set).items():
        out(f"Prime-lane range {name}: 2^{math.log2(v):.2f} {'<' if ok else '>='} p/2" + ("" if ok else "  VIOLATION"))
        if not ok:
            violations.append(f"prime-lane range {name} not below p/2")
    backends = lj.load_backends()
    summary = []
    for b in bs:
        if b > c["B_MAX"]:
            out(f"\nb = {b} exceeds prime::B_MAX = {c['B_MAX']}: skipped")
            continue
        r = ledger(c, b, m, backends, args.linked)
        print_ledger(r, out)
        violations += r["violations"]
        summary.append(r)
    if args.census:
        import json
        data = dict(schema=CENSUS_SCHEMA, cases=[census_case(c, r["b"], m, True) for r in summary])
        with open(args.census, "w") as fh:
            json.dump(data, fh, indent=1)
            fh.write("\n")
        out(f"\nCensus of the linked lane written to {os.path.relpath(args.census, ROOT)} (b = {[r['b'] for r in summary]}).")
    out("\n### Single-copy totals\n")
    out("| b | n | (t, s) | sum L (K) | sum L (F_p) | kappa_0 | lane without kappa_0 | lane with kappa_0 | "
        + " | ".join(f"{n} interactive" for n in BACKEND_ROWS) + " |")
    out("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | " + " | ".join("---:" for _ in BACKEND_ROWS) + " |")
    for r in summary:
        be = " | ".join("main opening" if n not in r["backends"] else "no row" if r["backends"][n] is None else f"2^{r['backends'][n]['interactive_error_log2']:.2f}"
                        for n in BACKEND_ROWS)
        out(f"| {r['b']} | {r['sh']['n']} | ({r['sh']['t']}, {r['sh']['s']}) | {r['sum_k']} | {r['sum_fp']} | "
            f"2^{math.log2(r['kappa0']):.3f} | 2^{math.log2(float(r['frontend'])):.3f} | 2^{math.log2(r['total']):.3f} | {be} |")
    out("")
    if violations:
        out("VIOLATIONS:")
        for v in violations:
            out(f"- {v}")
        return 1
    out("Every site and every squeeze run is within 2^-128 per query (grinding counted); no two sites share a run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
