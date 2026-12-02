"""Tests of the M-extension M-table generator (M14 item 1, 2): honest rows of every op satisfy every
R2_M / R128_M row and IntMul's relation (independent Python-int oracle), every committed column
is rejected by some row on some witness, the emitted artifacts match the manifest, and the
natural forgeries of rd (a flipped result bit, with Q and R re-solved for it) are not completable.

Note (review finding 8): liveness is "on some witness": R and z_R on multiplication
rows, Q's low half on MULW and z_R on some division rows are free by design; what must hold is that
rd is unique, which the forgery test checks on the natural completions."""
import hashlib
import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mtable as m  # noqa: E402

MASK = m.MASK


def forged_rows(op, xv, yv, w2):
    """Completions of a row claiming rd = w2: Q and R honest for (x, y), and, for divisions, Q (or
    R) taken from w2 with the other solved from x' = Q y' + R."""
    row, chains = m.honest_row(op, xv, yv)
    out = [dict(row, w=w2)]
    if op not in m.M_OPS[:5]:
        W = op.endswith("W")
        signed = op in ("DIV", "REM", "DIVW", "REMW")
        xp = (m.sext32(xv) if signed else xv & 0xFFFFFFFF) if W else xv
        yp = (m.sext32(yv) if signed else yv & 0xFFFFFFFF) if W else yv
        if op.startswith("DIV"):
            q = w2 & MASK
            r = (xp - q * yp) & MASK
        else:
            r = w2 & MASK
            q = ((m.s64(xp) - m.s64(r)) // m.s64(yp)) & MASK if m.s64(yp) not in (0,) and (m.s64(xp) - m.s64(r)) % m.s64(yp) == 0 else row["Q"]
        out.append(dict(row, w=w2, Q=q, R=r))
    return out


def completes(row, op):
    """Whether some choice of the chains (the carries the words force, every z_R and ov) satisfies
    every row. On division rows lo is x' - R (the only value with lo = x' + R + c3 bitwise)."""
    base = dict(C1=[0] * 64, C2=[0] * 64, C3=[0] * 64, C4=[0] * 64, zr=int(row["R"] == 0), ov=0)
    for zr in (0, 1):
        for ov in (0, 1):
            ch = dict(base, zr=zr, ov=ov)
            z = m.solve_row(row, ch)
            lo = m.val(z, "m.lo")
            if op not in m.M_OPS[:5]:
                W = op.endswith("W")
                signed = op in ("DIV", "REM", "DIVW", "REMW")
                xp = (m.sext32(row["x"]) if signed else row["x"] & 0xFFFFFFFF) if W else row["x"]
                lo = (xp - row["R"]) & MASK
            c3 = m.carries(lo, row["R"])
            ch = dict(ch, C3=c3)
            z = m.solve_row(row, ch)
            e, p, pp = m.val(z, "m.E"), m.val(z, "m.p"), m.val(z, "m.pp")
            ch = dict(ch, C1=m.carries(e, p), C2=m.carries((e + p) & MASK, pp))
            z = m.solve_row(row, ch)
            a = m.val(z, "m.R") ^ (MASK if z[m.s_x] else 0)
            ch = dict(ch, C4=m.carries(a, m.val(z, "m.yn"), z[m.s_x]))
            z = m.solve_row(row, ch)
            if not m.check_rows(z) and m.intmul_ok(z):
                return True
    return False


class MTable(unittest.TestCase):
    def test_honest_rows_satisfy_every_row(self):
        rng = random.Random(7)
        for op in m.M_OPS:
            pairs = [(x, y) for x in m.edge_values() for y in m.edge_values()]
            pairs += [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(100)]
            for xv, yv in pairs:
                _, z = m.honest_z(op, xv, yv)
                self.assertEqual((m.check_rows(z), m.intmul_ok(z)), ([], True), (op, hex(xv), hex(yv)))

    def test_simple_rows_need_no_general_prefix(self):
        """The general-row prefix of the frontend of specs/binary-jolt/jolt/ (J2.3, J10.2): on every simple operation
        (MUL, MULHU, MULW) the honest row with z_R = 0 has R = C1 = ... = C4 = 0 and satisfies every row, so it is
        valid beyond the prefix; on every general operation some row of the grid needs R or a chain."""
        rng = random.Random(13)
        pairs = [(x, y) for x in m.edge_values() for y in m.edge_values()]
        pairs += [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(100)]
        simple = ("MUL", "MULHU", "MULW")
        for op in m.M_OPS:
            needs = 0
            for xv, yv in pairs:
                row, chains = m.honest_row(op, xv, yv)
                nonzero = row["R"] != 0 or any(any(chains[c]) for c in ("C1", "C2", "C3", "C4")) or chains["ov"]
                needs += bool(nonzero)
                if op in simple:
                    self.assertFalse(nonzero, (op, hex(xv), hex(yv)))
                    z = m.solve_row(row, dict(chains, zr=0))
                    self.assertEqual((m.check_rows(z), m.intmul_ok(z)), ([], True), (op, hex(xv), hex(yv)))
            if op not in simple:
                self.assertGreater(needs, 0, op)

    def test_padding_rows_are_inert(self):
        row = dict(x=0x1234, y=MASK, w=0, cc=m.bits_to_int(m.carries(MASK, MASK)), k=0, Q=0, R=0, T=5)
        z = m.solve_row(row, dict(C1=[0] * 64, C2=[0] * 64, C3=[0] * 64, C4=[0] * 64, zr=0, ov=0))
        self.assertEqual((m.check_rows(z), m.intmul_ok(z)), ([], True))
        self.assertEqual([m.val(z, b) for b in ("m.a", "m.b", "m.lo", "m.hi")], [0, 0, 0, 0])

    def test_every_committed_column_is_rejected_on_some_witness(self):
        self.assertEqual(m.liveness(samples=8), [])

    def test_rd_is_unique_against_natural_forgeries(self):
        rng = random.Random(11)
        for op in m.M_OPS:
            for _ in range(12):
                xv, yv = rng.choice(m.edge_values() + [rng.getrandbits(64)]), rng.choice(m.edge_values() + [rng.getrandbits(64)])
                w = m.eval_op(op, xv, yv)
                self.assertTrue(completes(m.honest_row(op, xv, yv)[0], op), "the honest row completes")
                for b in (0, 31, 32, 63):
                    for row in forged_rows(op, xv, yv, w ^ (1 << b)):
                        self.assertFalse(completes(row, op), (op, hex(xv), hex(yv), b))

    def test_artifacts_match_the_generator(self):
        root = os.path.join(HERE, "..", "..", "..", "artifacts", "protocol", "m")
        with open(os.path.join(root, "manifest.json")) as fh:
            man = json.load(fh)
        matrices, dag, layout = m.emit()
        for name, value in (("matrices.json", matrices), ("dag.json", dag), ("layout.json", layout)):
            data = (json.dumps(value, indent=1, sort_keys=True) + "\n").encode()
            self.assertEqual(hashlib.sha256(data).hexdigest(), man["artifacts"][name], name)
        self.assertEqual((matrices["counts"]["f2_rows"], matrices["counts"]["f128_rows"]), (254, 14))
        self.assertEqual(layout["committed_bits_per_row"], 416)
        # Broadcast form (review finding 5): one guard list per block.
        guards = {}
        for d in dag["definitions"]:
            blk = next(b["name"] for b in layout["blocks"] if d["column"] in b["columns"])
            g = [tuple(c["guard"]) for c in d["select"]]
            self.assertEqual(guards.setdefault(blk, g), g, blk)


if __name__ == "__main__":
    unittest.main()
