"""Tests for the CPU circuit.

They cover:
- the committed-bit budget;
- honest traces satisfying every row;
- every committed column being bound by some row;
- out-of-EEI witnesses rejected by the rows themselves;
- the owner relations of the changed ports (fetch, Routers, store gate) on every cycle;
- faithful re-indexing of the matrices by the aligned layout;
- the rows of the reference domain;
- T72's cause-0 traps rejected by the rows (transfers to 2 (mod 4) retire);
- whole executions equal to the independent T72 RV64I oracle.
"""
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "protocol", "base"))

import circuit as cc  # noqa: E402
import datapath as dp  # noqa: E402
import datapath_rv64imac as d  # noqa: E402
import isa_fixtures as fx  # noqa: E402
import onecycle_datapath as od  # noqa: E402
import onecycle_microcode as om  # noqa: E402
import onecycle_router as orr  # noqa: E402

EBREAK = 0x100073
NOP = 0x13
FENCE = 0x0F


def addi(rd, rs1, imm):
    return fx.iword(0x13, 0, imm, rd, rs1)


def program_all_ops():
    """Straight-line coverage of every RV64I class, ending with EBREAK on x10."""
    w = [addi(1, 0, 5), addi(2, 0, -7), addi(4, 0, 2000), FENCE]
    for f3, upper in ((0, 0), (0, 32), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 32), (6, 0), (7, 0)):
        w.append(fx.rword(f3, upper, rd=3, rs1=1, rs2=2))
    for f3, upper in ((0, 0), (0, 32), (1, 0), (5, 0), (5, 32)):
        w.append(fx.rword(f3, upper, word=True, rd=5, rs1=2, rs2=1))
    for f3, imm in ((0, 3), (2, -1), (3, 9), (4, 0x55), (6, 0x0f0), (7, 0x7f), (1, 13), (5, 3), (5, 0x403)):
        w.append(fx.iword(0x13, f3, imm, rd=6, rs1=2))
    for f3, imm in ((0, 4), (1, 7), (5, 3), (5, 0x403)):
        w.append(fx.iword(0x1b, f3, imm, rd=7, rs1=2))
    w += [0x12345 << 12 | 0x37 | (8 << 7), 0x1000 | 0x17 | (9 << 7)]
    w += [fx.sword(3, 8, rs1=4, rs2=2), fx.sword(2, 16, rs1=4, rs2=1), fx.sword(1, 22, rs1=4, rs2=2),
          fx.sword(0, 25, rs1=4, rs2=1)]
    for f3 in range(7):
        w.append(fx.iword(0x03, f3, 8 if f3 in (3,) else 16, rd=11, rs1=4))
    for f3 in (0, 1, 4, 5, 6, 7):
        w.append(fx.bword(f3, 8, rs1=1, rs2=2))
        w.append(0)
    w += [fx.jword(8, rd=12), 0]
    here = len(w)
    w += [addi(13, 0, 4 * (here + 3)), fx.iword(0x67, 0, 0, rd=14, rs1=13), 0]
    w += [addi(10, 3, 0), EBREAK]
    return w


def taken_fix(words):
    """Make every branch taken, so each branch skips its illegal successor word."""
    out = []
    for raw in words:
        if raw & 0x7F == 0x63:
            f3 = (raw >> 12) & 7
            rs1, rs2 = {0: (1, 1), 1: (1, 2), 4: (2, 1), 5: (1, 1), 6: (1, 2), 7: (1, 1)}[f3]
            raw = fx.bword(f3, 8, rs1=rs1, rs2=rs2)
        out.append(raw)
    return out


def program_loop(iterations=40):
    w = [addi(1, 0, iterations), addi(2, 0, 0), addi(3, 0, 2000), addi(3, 3, 2000), addi(3, 3, 2000)]
    loop = len(w)
    w += [fx.sword(3, 0, rs1=3, rs2=2), fx.iword(0x03, 3, 0, rd=4, rs1=3),
          fx.rword(0, 0, rd=2, rs1=2, rs2=4), addi(2, 2, 7), fx.iword(0x13, 1, 3, rd=5, rs1=2),
          fx.rword(4, 0, rd=2, rs1=2, rs2=5), addi(3, 3, 8), addi(1, 1, -1)]
    w.append(fx.bword(1, 4 * (loop - len(w)), rs1=1, rs2=0))
    w += [addi(10, 2, 0), EBREAK]
    return w


PROGRAMS = {
    "all_ops": (taken_fix(program_all_ops()), 100, {250: 0x1122334455667788}),
    "all_ops_nop": ([NOP if x == 0 else x for x in taken_fix(program_all_ops())], 124, {250: 0x1122334455667788}),
    "loop": (program_loop(), 600, None),
    # SLLI at pc 0 runs active; the program halts at EBREAK, and its halted cycles fetch the EBREAK row.
    "slli_at_0": ([fx.iword(0x13, 1, 3, rd=1, rs1=2), addi(10, 1, 0), EBREAK], 12, None),
    # Misaligned SD at pc 4 traps with cause 6; the halted cycles fetch the store row.
    "halted_on_store": ([addi(1, 0, 4), fx.sword(3, 1, rs1=1, rs2=1)], 10, None),
    # Traps at nonzero PCs: misaligned load (4), ECALL (8), illegal (2). RV64IMAC (IALIGN = 16): the
    # JALR and the branch to 2 (mod 4) retire (T72 trapped with cause 0) and reach a zero parcel,
    # the illegal row: cause 2 at pc 6 and at pc 10.
    "trap_load": ([NOP, NOP, fx.iword(0x03, 3, 4, rd=1, rs1=0)], 8, None),
    "trap_ecall": ([NOP, NOP, 0x73], 8, None),
    "trap_illegal": ([NOP, NOP, 0xFFFFFFFF], 8, None),
    "trap_jalr": ([addi(1, 0, 6), fx.iword(0x67, 0, 0, rd=2, rs1=1)], 8, None),
    "trap_branch": ([NOP, fx.bword(0, 6, rs1=0, rs2=0)], 8, None),
    "store_word_0": ([addi(1, 0, 77), fx.sword(3, 0, rs1=0, rs2=1), fx.iword(0x03, 3, 0, rd=10, rs1=0), EBREAK], 10, None),
    "ram_top_word": ([0x800 << 12 | 0x37 | (1 << 7), addi(1, 1, -8), addi(2, 0, 9), fx.sword(3, 0, rs1=1, rs2=2),
                      fx.iword(0x03, 3, 0, rd=10, rs1=1), EBREAK], 12, None),
}
EXPECTED_CAUSE = {"halted_on_store": 6, "trap_load": 4, "trap_ecall": 8, "trap_illegal": 2,
                  "trap_jalr": 2, "trap_branch": 2}
EXPECTED_HALT_PC = {"trap_jalr": 6, "trap_branch": 10}


def run(words, cycles, memory=None, log_ram_words=d.DEFAULT_LOG_RAM_WORDS):
    return d.execute(words, memory=memory, cycles=cycles, log_ram_words=log_ram_words)


def traces():
    out = {}
    for name, (words, cycles, memory) in PROGRAMS.items():
        records, machine = run(words, cycles, memory=memory)
        out[name] = (words, records, machine)
    return out


BUILT = d.build_candidate()
TRACES = traces()


def solve(record, public_output):
    c = BUILT["circuit"]
    return c.solve(d.instance_inputs(c, record, public_output))


def failing_rows(z):
    em = BUILT["emitted"]
    return [em["f2"][i]["label"] for i in cc.check_f2(em, z)] + \
           [" ".join(l[0] for l in em["f128"][i]["labels"]) for i in cc.check_f128(em, z)]


class V3Circuit(unittest.TestCase):
    def test_budget_and_liveness(self):
        s = d.summary()
        self.assertEqual(s["committed_bits"], 232)
        live = s["liveness"]
        # the M extension: mop bits 13..15 are zero in every ROM row (premise P2) and read by no row (Shout
        # authenticates them with rom3).
        self.assertEqual((live["dead_direct"], live["unconstrained_direct"], live["unread_nonconstant"]),
                         ([], [], ["c0.rom.mop[13]", "c0.rom.mop[14]", "c0.rom.mop[15]"]))
        self.assertEqual((s["f2_rows"], s["f128_rows"]), (81, 22))

    def test_honest_traces_satisfy_every_row(self):
        for name, (_, records, machine) in TRACES.items():
            report = d.check_trace(records)
            self.assertTrue(report["rows_ok"], (name, report["failures"]))
            self.assertEqual(report["next_failures"], [], name)
            self.assertTrue(machine.halt, name)
            self.assertEqual(machine.cause, EXPECTED_CAUSE.get(name, 3), name)
            if name in EXPECTED_CAUSE:
                self.assertNotEqual(machine.pc, 0, name)
            if name in EXPECTED_HALT_PC:
                self.assertEqual(machine.pc, EXPECTED_HALT_PC[name], name)
                # The transfer retired: its link was written (JALR rd = x2 <- 8).
                if name == "trap_jalr":
                    self.assertEqual(machine.regs[2], 8)

    def test_every_direct_column_is_rejected_by_some_row(self):
        """Flipping any committed bit violates a row on at least one cycle. No claim excuses a column."""
        em = BUILT["emitted"]
        direct = [w["id"] for w in em["wires"] if w["kind"] == "direct"]
        caught = set()
        for name in ("all_ops", "loop", "halted_on_store", "store_word_0", "trap_jalr"):
            _, records, _ = TRACES[name]
            pub = dp._public_output(records)
            for record in records[:: max(1, len(records) // 40)] + records[-2:]:
                z = solve(record, pub)
                for col in direct:
                    if col in caught:
                        continue
                    z[col] ^= 1
                    if cc.check_f2(em, z) or cc.check_f128(em, z):
                        caught.add(col)
                    z[col] ^= 1
        missing = [em["wires"][c]["name"] for c in direct if c not in caught]
        self.assertEqual(missing, [])

    def test_forged_out_of_bounds_witnesses_are_rejected_by_rows(self):
        """Run the unbounded T72 machine and truncate to binary-jolt widths: the bound rows must fail."""
        def forged(words, cycles):
            rom, m, out = om.MicroROM(words), dp.initial_machine(None, None), []
            for _ in range(cycles):
                rec, m = od.micro_step(rom, m)
                out.append(rec)
            return out

        c = BUILT["circuit"]

        def is_defined(name):
            seg = c.segments.get(name)
            return seg is not None and seg["ids"][0] in c.defined

        def values(rec):
            """Every input port the forged record supplies; virtual-defined ports are solved."""
            P, side = rec["ports"], rec["side"]
            # the M extension: the T72 machine has no mop field or coverage port (RV64I programs: both 0).
            v = {"public.output": 0, "c0.rom.mop": 0, "c0.mcov": 0}
            for n, x in P.items():
                if n in ("fetch", "ramrv") or (n.startswith("rom.") and n[4:] in d.ROM_UNREAD):
                    continue
                if not is_defined("c0." + n):
                    v["c0." + n] = x
            v["c0.ly"] = dp.apply_load_router(P["ramrv"], side["router"]["q_ld"], side["offset"])
            for part in ("state", "next"):
                for n, x in rec[part].items():
                    if n != "ph":
                        key = f"c0.state.{n}" if part == "state" else f"next.{n}"
                        v[key] = x & 0xFFFF if n == "pc" else x
            return v

        defined_ports = sorted(n for n in forged([EBREAK], 1)[0]["ports"] if is_defined("c0." + n))
        self.assertEqual(defined_ports, ["ra1", "ra2", "ramaddr", "wa"])
        cases = [
            ("store at word 2^27", [addi(1, 0, 1), fx.iword(0x13, 1, 30, rd=1, rs1=1), fx.sword(3, 0, rs1=1, rs2=0)], 2, "ram.address_bound"),
            ("load at word 2^20", [addi(1, 0, 1), fx.iword(0x13, 1, 23, rd=1, rs1=1), fx.iword(0x03, 3, 0, rd=2, rs1=1)], 2, "ram.address_bound"),
            ("JALR to 0x10000", [0x10 << 12 | 0x37 | (1 << 7), fx.iword(0x67, 0, 0, rd=0, rs1=1)], 1, "jalr_target_bound"),
            ("JAL to a negative target", [fx.jword(-8, rd=0)], 0, "static_target_bound"),
        ]
        image = [0] * (1 << 14)
        image[0] = fx.jword(0xFFFC, rd=0)
        image[(1 << 14) - 1] = fx.bword(1, 8, rs1=0, rs2=0)
        cases.append(("sequential successor 0x10000", image, 1, "sequential_bound"))
        for label, words, index, row in cases:
            rec = forged(words, index + 1)[index]
            bad = failing_rows(c.solve(c.inputs_from(values(rec))))
            self.assertTrue(any(row in b for b in bad), (label, bad))
        # The honest binary-jolt machine refuses to produce them.
        with self.assertRaises(d.Unsatisfiable):
            run(cases[0][1], 8)
        with self.assertRaises(d.Unsatisfiable):
            run(cases[2][1], 8)
        # Misaligned faults take priority over the bounds: a misaligned far store traps normally.
        _, m = run([addi(1, 0, 1), fx.iword(0x13, 1, 30, rd=1, rs1=1), fx.sword(3, 1, rs1=1, rs2=0)], 8)
        self.assertEqual((m.halt, m.cause), (True, 6))


class V3OwnerRelations(unittest.TestCase):
    """Ports owned outside the CPU follow their owners' definitions on every cycle (changes D and E)."""

    def test_owner_relations(self):
        c = BUILT["circuit"]
        for name, (words, records, _) in TRACES.items():
            rom = d.Image(words)
            pub = dp._public_output(records)
            memory = dict(PROGRAMS[name][2] or {})
            for j, rec in enumerate(records):
                P, side = rec["ports"], rec["side"]
                row = d.fetch_row(rom, rec["state"]["pc"])
                f, q = row["fields"], row["router"]
                # (D) Shout: every ROM port equals the row at pc[0:16] (the RV64IMAC protocol), active or not.
                for field, _ in om.ROM_W_FIELDS:
                    if field not in d.ROM_UNREAD:
                        self.assertEqual(P[f"rom.{field}"], f[field], (name, j, field))
                self.assertEqual(side["router"], dict(q), (name, j))
                z = solve(rec, pub)
                val = lambda seg: c.value(z, seg)
                xa, b, offset = val("c0.xa"), val("c0.b"), val("c0.offset")
                # The reference record carries exactly the committed fetch index and offset.
                self.assertEqual(rec["fetch"], rec["state"]["pc"], (name, j))
                self.assertEqual(side["offset"], offset, (name, j))
                # Universal shift Router over the circuit's direct XA and B.
                self.assertEqual(P["rx"], orr.apply(q["q_kind"], b, xa), (name, j))
                # RAM Twist read at the committed word index (0 without an access).
                ramrv = rec["ramrv"]
                self.assertEqual(ramrv, memory.get(P["ramaddr"], 0), (name, j))
                # (E) ungated load Router, gated store Router.
                self.assertEqual(P["ly"], dp.apply_load_router(ramrv, q["q_ld"], offset), (name, j))
                gate = val("c0.memory_access")
                expect = dp.apply_store_router(ramrv, P["rv2"], q["q_st"], offset) if gate else 0
                self.assertEqual(side["inc"], expect, (name, j))
                if side["inc"]:
                    new = ramrv ^ side["inc"]
                    if new:
                        memory[P["ramaddr"]] = new
                    else:
                        memory.pop(P["ramaddr"], None)
        halted = [r for r in TRACES["halted_on_store"][1] if r["state"]["halt"]]
        self.assertTrue(halted and all(r["side"]["inc"] == 0 for r in halted))
        self.assertTrue(any(r["side"]["router"]["q_st"] for r in halted))


class Rv64imacImage(unittest.TestCase):
    def test_rows_of_the_reference_domain(self):
        """Image.row is word_row at pc = 0 (mod 4), the zero-parcel illegal row (pc4 = pc + 2) at any
        even pc, the all-zero row at odd pcs; anything else is the Rust compiler's (Q4)."""
        words = [addi(1, 0, 5), 0x0000_0001, 0x0013_0000, EBREAK, 0, 0xFFFFFFFF]
        image = d.Image(words)
        for k, raw in enumerate(words):
            if raw & 0xFFFF == 0 or raw & 3 == 3:
                self.assertEqual(image.row(4 * k)["fields"], d.word_row(raw, 4 * k)["fields"], k)
            else:
                self.assertRaises(d.OutsideReference, image.row, 4 * k)
                self.assertRaises(d.OutsideReference, d.word_row, raw, 4 * k)
        self.assertEqual(image.row(16)["fields"]["pc4"], 18)          # the zero word: a zero parcel
        self.assertEqual(image.row(6)["fields"]["pc4"], 8)            # zero upper half of word 1
        self.assertEqual((image.row(6)["fields"]["strap"], image.row(6)["fields"]["scause"]), (1, 2))
        self.assertRaises(d.OutsideReference, image.row, 2)            # upper half of ADDI: Rust's
        self.assertRaises(d.OutsideReference, image.row, 10)           # 0x0013 at pc 10: Rust's
        for pc in (1, 3, 0xFFFF):
            r = image.row(pc)
            self.assertFalse(any(r["fields"].values()) or any(r["router"].values()), pc)
        # T72's tmis (target bit 1 of JAL/branches) is cleared (P3).
        j = d.word_row(fx.jword(6, rd=1), 0)
        self.assertEqual((j["fields"]["tmis"], j["fields"]["target"]), (0, 6))


class V3Layout(unittest.TestCase):
    def test_layout_is_aligned_and_reindexed_rows_hold(self):
        import layout_rv64imac
        lay = layout_rv64imac.segments()
        spans = sorted((b["base"], b["size"]) for b in lay["blocks"])
        for base, size in spans:
            self.assertEqual(base % size, 0)
        for (b0, s0), (b1, _) in zip(spans, spans[1:]):
            self.assertLessEqual(b0 + s0, b1)
        self.assertEqual(lay["committed_bits_per_cycle"], 232)
        em, perm = BUILT["emitted"], lay["column_to_z"]
        f2 = [[[perm[x] for x in row[s]] for s in ("A", "B", "C")] for row in em["f2"]]
        f128 = [[[(perm[x], k) for x, k in row[s]] for s in ("A", "B", "C")] for row in em["f128"]]
        used = set(perm.values())
        for name in ("all_ops", "loop", "halted_on_store"):
            _, records, _ = TRACES[name]
            pub = dp._public_output(records)
            for rec in records[::7]:
                z = solve(rec, pub)
                zp = [0] * (1 << layout_rv64imac.Z_BITS)
                for col, v in enumerate(z):
                    zp[perm[col]] = v
                for a, bb, cc_ in f2:
                    ev = lambda cols: sum(zp[x] for x in cols) & 1
                    self.assertEqual(ev(a) & ev(bb), ev(cc_))
                for a, bb, cc_ in f128:
                    self.assertEqual(cc.gf128_mul(cc._sparse(a, zp), cc._sparse(bb, zp)), cc._sparse(cc_, zp))
                self.assertTrue(all(zp[i] == 0 for i in range(len(zp)) if i not in used))


class CauseZeroTraps(unittest.TestCase):
    def test_cause_zero_traps_are_rejected(self):
        """T72's misaligned-target and misaligned-PC traps (cause 0) have no RV64IMAC witness: the rows
        force a running cycle with neither a static trap nor a memory fault to continue."""
        c = BUILT["circuit"]

        def t72(words, cycles, pc=0):
            rom, m, out = om.MicroROM(words), dp.initial_machine(None, None), []
            m = dp.Machine(pc, 0, False, 0, m.regs, m.mem)
            for _ in range(cycles):
                rec, m = od.micro_step(rom, m)
                out.append(rec)
            return out

        cases = [("JALR to 6", [addi(1, 0, 6), fx.iword(0x67, 0, 0, rd=2, rs1=1)], 1),
                 ("branch to 10", [NOP, fx.bword(0, 6, rs1=0, rs2=0)], 1),
                 ("JAL to 2", [fx.jword(2, rd=1)], 0),
                 # T72's misaligned-PC trap: a running cycle at pc 2 halts with cause 0.
                 ("running at pc 2", [NOP, NOP], 0, 2)]
        for label, words, index, *pc in cases:
            rec = t72(words, index + 1, *pc)[index]
            self.assertEqual((rec["next"]["halt"], rec["next"]["cause"]), (1, 0), label)
            values = {"public.output": 0, "c0.rom.mop": 0, "c0.mcov": 0}
            for n, x in rec["ports"].items():
                if n in ("fetch", "ramrv") or (n.startswith("rom.") and n[4:] in d.ROM_UNREAD):
                    continue
                seg = c.segments.get("c0." + n)
                if seg is not None and seg["ids"][0] in c.defined:
                    continue
                values["c0." + n] = x
            values["c0.ly"] = 0
            for part in ("state", "next"):
                for n, x in rec[part].items():
                    if n != "ph":
                        values[f"c0.state.{n}" if part == "state" else f"next.{n}"] = x
            bad = failing_rows(c.solve(c.inputs_from(values)))
            self.assertTrue(any("next.halt" in x for x in bad), (label, bad))


class V3AgainstIndependentOracle(unittest.TestCase):
    """Whole executions inside the binary-jolt bounds equal the independent T72 RV64I oracle."""

    def _compare(self, words, cycles):
        import oracle
        rom = b"".join(w.to_bytes(4, "little") for w in words) + bytes(65536 - 4 * len(words))
        ref = oracle.run_rom(rom, max_steps=cycles)
        _, memory = oracle.initial()
        records, m = run(words, cycles, memory=memory)
        self.assertTrue(m.halt and m.cause == 3)
        self.assertEqual(tuple(m.regs[:32]), ref["state"].registers)
        self.assertEqual({k: v for k, v in m.mem.items() if v}, {k: v for k, v in ref["memory"].items() if v})
        self.assertEqual(dp._public_output(records), ref["output_u64"])
        self.assertTrue(d.check_trace(records)["rows_ok"])

    def test_all_ops_with_legal_filler(self):
        self._compare(PROGRAMS["all_ops_nop"][0], 124)

    def test_loop_with_memory(self):
        self._compare(program_loop(), 600)

    def test_random_alu_programs(self):
        rng = random.Random(11)
        for _ in range(6):
            w = [addi(i, 0, rng.randrange(-2048, 2048)) for i in range(1, 8)]
            for _ in range(40):
                kind = rng.randrange(3)
                rd, rs1, rs2 = rng.randrange(1, 8), rng.randrange(1, 8), rng.randrange(1, 8)
                if kind == 0:
                    f3, up = rng.choice(((0, 0), (0, 32), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 32), (6, 0), (7, 0)))
                    word = rng.random() < 0.3 and (f3, up) in ((0, 0), (0, 32), (1, 0), (5, 0), (5, 32))
                    w.append(fx.rword(f3, up, word=word, rd=rd, rs1=rs1, rs2=rs2))
                elif kind == 1:
                    w.append(fx.iword(0x13, rng.choice((0, 2, 3, 4, 6, 7)), rng.randrange(-2048, 2048), rd=rd, rs1=rs1))
                else:
                    f3 = rng.choice((1, 5))
                    upper = 0x400 if f3 == 5 and rng.random() < 0.5 else 0  # SRAI; SLLI has no variant
                    w.append(fx.iword(0x13, f3, rng.randrange(64) | upper, rd=rd, rs1=rs1))
            w += [fx.rword(4, 0, rd=10, rs1=1, rs2=2), EBREAK]
            self._compare(w, 64)


if __name__ == "__main__":
    unittest.main()
