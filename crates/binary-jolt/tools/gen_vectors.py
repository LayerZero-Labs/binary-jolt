"""Reference vectors for the Rust binary-jolt executor (T74; read-only use of the integrated T73 tools).

Run:  python3 -I crates/binary-jolt/tools/gen_vectors.py <repository root> crates/binary-jolt/tests/data/vectors.json

Runs the reviewed reference machine (datapath_rv64imac.micro_step) on the T73 test programs, trap
programs, unsatisfiable programs and seeded random programs, and dumps every per-cycle value the
Rust executor produces, the instance input segment values (datapath_rv64imac.instance_inputs) and the
solved z vector in layout (z) order. It also dumps compiled ROM rows for a corpus of raw words.

RV64IMAC (IALIGN = 16, specs/binary-jolt/rv64imac.md): the reference covers RV64I rows (Q4). A
program that transfers to a parcel the Python reference does not compile (a compressed parcel or a
32-bit parcel at pc = 2 mod 4) stops there with `outside` = {cycle, reason}: the records before it
are reference records, the Rust executor continues (no `final`). The ROM corpus holds the RV64IMAC rows
of 4-aligned words with a 32-bit or zero low parcel (`datapath_rv64imac.word_row`).
"""
import json
import os
import random
import sys

ROOT = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
V3 = os.path.join(ROOT, "tools", "protocol", "cpu")
V2 = os.path.join(ROOT, "tools", "protocol", "base")
ART = os.path.join(ROOT, "artifacts", "protocol", "cpu", "ram20")
sys.path[:0] = [V3, V2]

import circuit as cc  # noqa: E402
import datapath_rv64imac as d  # noqa: E402
import isa_fixtures as fx  # noqa: E402
import onecycle_microcode as om  # noqa: E402
import oracle  # noqa: E402
import test_datapath_rv64imac as tv  # noqa: E402

L = d.DEFAULT_LOG_RAM_WORDS
BUILT = d.build_candidate(L)
C, EM = BUILT["circuit"], BUILT["emitted"]
LAYOUT = json.load(open(os.path.join(ART, "layout.json")))
C2Z = {int(k): v for k, v in LAYOUT["column_to_z"].items()}
assert len(C2Z) == len(EM["wires"])
INPUT_SEGMENTS = [n for n, s in C.segments.items()
                  if s["kind"] != "const" and not any(i in C.defined for i in s["ids"])]
SCHEMA = json.load(open(os.path.join(ART, "rom-schema.json")))
W_FIELDS = [(n, w) for n, w in SCHEMA["rom_w_fields"]]
assert [n for n, _ in W_FIELDS] == [n for n, _ in d.ROM_W_FIELDS if n not in d.ROM_UNREAD]
W_WIDTH = sum(w for _, w in W_FIELDS)
MANIFEST = json.load(open(os.path.join(ART, "manifest.json")))


def _sha(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# Vectors are only meaningful if the emitted artifacts come from the reference being run.
GEN = MANIFEST["generator_sha256"]
assert _sha(os.path.join(V3, "datapath_rv64imac.py")) == GEN["datapath_rv64imac.py"], "artifacts stale vs datapath_rv64imac.py"
for _name, _digest in GEN.get("imported_t72", {}).items():
    assert _sha(os.path.join(V2, _name)) == _digest, ("artifacts stale vs", _name)

EBREAK = 0x100073
NOP = 0x13


def addi(rd, rs1, imm):
    return fx.iword(0x13, 0, imm, rd, rs1)


def loop_program(iterations):
    """test_datapath_rv64imac.test_loop_with_memory with a configurable count (40 in the T73 test)."""
    w = [addi(1, 0, iterations), addi(2, 0, 0), addi(3, 0, 2000), addi(3, 3, 2000), addi(3, 3, 2000)]
    loop = len(w)
    w += [fx.sword(3, 0, rs1=3, rs2=2), fx.iword(0x03, 3, 0, rd=4, rs1=3), fx.rword(0, 0, rd=2, rs1=2, rs2=4),
          addi(2, 2, 7), fx.iword(0x13, 1, 3, rd=5, rs1=2), fx.rword(4, 0, rd=2, rs1=2, rs2=5),
          addi(3, 3, 8), addi(1, 1, -1)]
    w.append(fx.bword(1, 4 * (loop - len(w)), rs1=1, rs2=0))
    w += [addi(10, 2, 0), EBREAK]
    return w


def wbits(fields):
    v, off = 0, 0
    for n, w in W_FIELDS:
        v |= fields.get(n, 0) << off  # the M extension: the T72 ROM has no mop field (base rows: mop = 0)
        off += w
    assert off == W_WIDTH
    return v


def z_hex(record, public_output):
    z = C.solve(d.instance_inputs(C, record, public_output))
    assert not cc.check_f2(EM, z) and not cc.check_f128(EM, z)
    v = 0
    for col, bit in enumerate(z):
        v |= bit << C2Z[col]
    return format(v, "x")


def segment_values(record, public_output):
    bits = d.instance_inputs(C, record, public_output)
    out = {}
    for name in INPUT_SEGMENTS:
        out[name] = sum(bits[col] << k for k, col in enumerate(C.segments[name]["ids"]))
    return out


def run_program(name, words, cycles, memory=None, registers=None):
    rom = om.MicroROM(words)
    m = d.dp.initial_machine(memory, registers)
    regs_before = list(m.regs)
    records, unsat, outside = [], None, None
    for j in range(cycles):
        try:
            record, after = d.micro_step(rom, m, L)
        except d.Unsatisfiable as e:
            unsat = dict(cycle=j, reason=str(e))
            break
        except d.OutsideReference as e:
            outside = dict(cycle=j, reason=str(e))
            break
        P, s = record["ports"], record["side"]
        record["inc_reg"] = P["wv"] ^ regs_before[P["wa"]]
        regs_before = list(after.regs)
        records.append(record)
        m = after
    po = d.dp._public_output(records)
    out_records = []
    for r in records:
        P, s = r["ports"], r["side"]
        row = dict(state=r["state"], next=r["next"], fetch=r["fetch"], ramrv=r["ramrv"], inc_reg=r["inc_reg"],
                   rom={k[4:]: v for k, v in P.items() if k.startswith("rom.")},
                   ports={k: v for k, v in P.items() if not k.startswith("rom.")},
                   side=dict(memory_access=int(s["memory_access"]), offset=s["offset"], inc_ram=s["inc"],
                             normal=int(s["normal"]), q_kind=s["router"]["q_kind"], q_st=s["router"]["q_st"],
                             q_ld=s["router"]["q_ld"], operand_b=s["operand_b"]))
        if unsat is None and outside is None:
            row["inputs"] = segment_values(r, po)
            row["z"] = z_hex(r, po)
        out_records.append(row)
    result = dict(name=name, words=list(words), memory=sorted([k, v] for k, v in (memory or {}).items()),
                  registers=registers, cycles=cycles, log_ram_words=L, records=out_records,
                  public_output=po, unsat=unsat, outside=outside)
    if unsat is None and outside is None:
        report = d.check_trace(records, L, po)
        assert report["rows_ok"] and not report["next_failures"], (name, report)
        result["final"] = dict(pc=m.pc, halt=int(m.halt), cause=m.cause, regs=list(m.regs),
                               memory=sorted([k, v] for k, v in m.mem.items() if v))
    return result


def random_program(rng, length):
    """Seeded mixed RV64I program: every class, pointer bases x2/x10 kept, EBREAK at the end."""
    regs = [1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]
    src = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12]
    w = []
    for i in range(length - 2):
        kind = rng.choice("alu alu alui alui shift shifti w wi lui load load store store branch jal jalr misc".split())
        rd, rs1, rs2 = rng.choice(regs), rng.choice(src), rng.choice(src)
        if kind == "alu":
            f3, up = rng.choice([(0, 0), (0, 32), (2, 0), (3, 0), (4, 0), (6, 0), (7, 0), (1, 0), (5, 0), (5, 32)])
            w.append(fx.rword(f3, up, rd=rd, rs1=rs1, rs2=rs2))
        elif kind == "alui":
            f3 = rng.choice([0, 2, 3, 4, 6, 7])
            w.append(fx.iword(0x13, f3, rng.randrange(-2048, 2048), rd=rd, rs1=rs1))
        elif kind == "shift":
            f3, up = rng.choice([(1, 0), (5, 0), (5, 32)])
            w.append(fx.rword(f3, up, word=rng.random() < 0.5, rd=rd, rs1=rs1, rs2=rs2))
        elif kind == "shifti":
            f3, hi = rng.choice([(1, 0), (5, 0), (5, 0x400)])
            if rng.random() < 0.5:
                w.append(fx.iword(0x1b, f3, hi | rng.randrange(32), rd=rd, rs1=rs1))
            else:
                w.append(fx.iword(0x13, f3, hi | rng.randrange(64), rd=rd, rs1=rs1))
        elif kind == "w":
            f3, up = rng.choice([(0, 0), (0, 32)])
            w.append(fx.rword(f3, up, word=True, rd=rd, rs1=rs1, rs2=rs2))
        elif kind == "wi":
            w.append(fx.iword(0x1b, 0, rng.randrange(-2048, 2048), rd=rd, rs1=rs1))
        elif kind == "lui":
            w.append(rng.choice([0x37, 0x17]) | (rd << 7) | (rng.randrange(1 << 20) << 12))
        elif kind == "load":
            off = 8 * rng.randrange(-8, 9) + (rng.choice([1, 2, 4, 6]) if rng.random() < 0.03 else 0)
            w.append(fx.iword(0x03, rng.randrange(7), off, rd=rd, rs1=rng.choice([2, 10])))
        elif kind == "store":
            off = 8 * rng.randrange(-8, 9) + (rng.choice([1, 2, 3, 4]) if rng.random() < 0.03 else 0)
            w.append(fx.sword(rng.randrange(4), off, rs1=rng.choice([2, 10]), rs2=rs2))
        elif kind == "branch":
            off = 6 if rng.random() < 0.02 else rng.choice([4, 8, 12])
            w.append(fx.bword(rng.choice([0, 1, 4, 5, 6, 7]), off, rs1=rs1, rs2=rs2))
        elif kind == "jal":
            w.append(fx.jword(6 if rng.random() < 0.02 else rng.choice([4, 8, 12]), rd=rd))
        elif kind == "jalr":
            # JALR to the next-but-one word through a freshly built absolute target.
            low = 2 if rng.random() < 0.03 else rng.choice([0, 0, 1])
            w.append(addi(rd, 0, 4 * (len(w) + 3) + low))
            w.append(fx.iword(0x67, 0, 0, rd=rng.choice(regs), rs1=rd))
        else:
            w.append(rng.choice([0x73, 0xFFFFFFFF, 0, EBREAK]) if rng.random() < 0.05 else rng.choice([NOP, 0x0f, 0x0ff0000f]))
    w = w[:length - 2] + [addi(10, rng.choice(regs), 0), EBREAK]
    return w


def rom_corpus(rng):
    """Raw words for decode/compile cross-checks: templates with fields, then biased random words."""
    out = []
    for name, raw in om.TEMPLATES.items():
        for _ in range(8):
            noise = rng.randrange(1 << 32)
            out.append(raw | (noise & ((31 << 7) | (31 << 15))))
            if raw & 0x7f in (0x13, 0x1b) and (raw >> 12) & 3 == 1:  # immediate shifts: random shamt
                out.append(raw | (noise & ((31 << 7) | (31 << 15) | (63 << 20))))
            elif raw & 0x7f not in (0x33, 0x3b, 0x73):
                out.append(raw | (noise & 0xFFF00F80) if raw & 0x7f in (0x13, 0x1b, 0x03, 0x67, 0x0f)
                           else raw | (noise & 0xFFFFFF80) if raw & 0x7f in (0x37, 0x17, 0x6f)
                           else raw | (noise & 0xFE0FFF80 & ~(7 << 12)))
            else:
                out.append(raw | (noise & ((31 << 7) | (31 << 15) | (31 << 20))))
    majors = [0x37, 0x17, 0x6F, 0x67, 0x63, 0x03, 0x23, 0x13, 0x33, 0x1B, 0x3B, 0x0F, 0x73]
    for _ in range(3000):
        r = rng.randrange(1 << 32)
        if rng.random() < 0.85:
            r = (r & ~0x7F) | rng.choice(majors)
        if rng.random() < 0.4:
            r = (r & 0x01FFFFFF) | (rng.choice([0, 32, 16 << 1, 1]) << 25)
        out.append(r)
    out += [0, 0xFFFFFFFF, 0x73, EBREAK, 0x100f, 0x0000000f, 0x8000000f, 0x00200073]
    rows = []
    for k, raw in enumerate(out):
        pc = 4 * rng.randrange(1 << 14) if k % 3 else 4 * (k % (1 << 14))
        try:
            f = d.word_row(raw, pc)
        except d.OutsideReference:
            continue
        fields = dict(f["fields"])
        rows.append(dict(raw=raw, pc=pc, op=f["op"], fields=fields, router=dict(f["router"]),
                         wbits=format(wbits(fields), "x")))
    return rows


def main():
    rng = random.Random(0x5EED_0003)
    programs = []
    mem250 = {250: 0x1122334455667788}
    programs.append(run_program("all_ops_taken", tv.taken_fix(tv.program_all_ops()), 128, mem250))
    programs.append(run_program("all_ops_not_taken", tv.program_all_ops(), 64, mem250))
    # test_datapath_rv64imac.PROGRAMS, run to the next multiple of 64 cycles (halted cycles repeat).
    for name, (words, cycles, memory) in tv.PROGRAMS.items():
        programs.append(run_program(f"t73_{name}", words, -(-cycles // 64) * 64, memory))
    _, oracle_mem = oracle.initial()
    nop_filled = [NOP if w == 0 else w for w in tv.taken_fix(tv.program_all_ops())]
    programs.append(run_program("all_ops_nop_filler", nop_filled, 128, oracle_mem))
    programs.append(run_program("loop_with_memory", loop_program(40), 640, oracle_mem))
    pub = bytes(range(1, 129))
    priv = bytes(range(200, 256)) + bytes(range(0, 72))
    _, io_mem = oracle.initial(pub, priv, [(0, 0x8877665544332211), (8, 0xFEDCBA9876543210)])
    programs.append(run_program("io_windows_sum", [
        fx.iword(0x03, 3, 0, rd=5, rs1=10), fx.iword(0x03, 3, 128, rd=6, rs1=10),
        fx.iword(0x03, 0, 135, rd=7, rs1=10), fx.iword(0x03, 3, 8, rd=8, rs1=0),
        fx.rword(0, 0, rd=10, rs1=5, rs2=6), fx.rword(0, 0, rd=10, rs1=10, rs2=7),
        fx.rword(4, 0, rd=10, rs1=10, rs2=8), EBREAK], 64, io_mem))
    traps = dict(
        trap_misaligned_ld=[fx.iword(0x03, 3, 4, rd=1, rs1=0)],
        trap_ecall=[0x73],
        trap_illegal=[0xFFFFFFFF],
        trap_jal_misaligned=[fx.jword(6, rd=1)],
        trap_sd_misaligned=[addi(1, 0, 3), fx.sword(3, 0, rs1=1, rs2=0)],
        trap_sh_misaligned=[addi(1, 0, 5), fx.sword(1, 0, rs1=1, rs2=10)],
        trap_jalr_misaligned=[addi(1, 0, 6), fx.iword(0x67, 0, 0, rd=3, rs1=1)],
        trap_branch_misaligned=[fx.bword(0, 6, rs1=0, rs2=0)],
        trap_empty_rom=[],
        halted_row0_load_ld=[fx.iword(0x03, 3, 4, rd=1, rs1=0)],
        halted_row0_load_lw=[fx.iword(0x03, 2, 2, rd=1, rs1=0)],
        halted_row0_load_lb=[fx.iword(0x03, 0, 7, rd=1, rs1=0), EBREAK],
        halted_row0_shift=[fx.iword(0x13, 1, 3, rd=1, rs1=10), fx.rword(5, 32, word=True, rd=3, rs1=1, rs2=2), EBREAK],
        halted_row0_sraw=[fx.rword(5, 32, word=True, rd=3, rs1=10, rs2=2), EBREAK],
        halted_row0_beq=[fx.bword(0, 8, rs1=10, rs2=2), 0, EBREAK],
        halted_row0_store=[fx.sword(3, 8, rs1=10, rs2=2), EBREAK],
        ebreak_first=[EBREAK],
    )
    word0 = {0: 0x8877665544332211}
    for name, words in traps.items():
        programs.append(run_program(name, words, 64, word0 if name.startswith("halted") else None))
    end_of_image = [fx.jword(65528, rd=0)] + [0] * (16384 - 3) + [NOP, NOP]
    unsat = dict(
        unsat_ram_bound=[addi(1, 0, 1), fx.iword(0x13, 1, 30, rd=1, rs1=1), fx.sword(3, 0, rs1=1, rs2=0)],
        unsat_jump_image=[0x10 << 12 | 0x37 | (1 << 7), fx.iword(0x67, 0, 0, rd=0, rs1=1)],
        unsat_branch_back=[NOP, fx.bword(0, -8, rs1=0, rs2=0)],
        unsat_load_negative=[fx.iword(0x03, 3, -8, rd=1, rs1=0)],
        unsat_sequential_end=end_of_image,
        unsat_jal_far=[fx.jword(0x10000, rd=1)],
    )
    for name, words in unsat.items():
        programs.append(run_program(name, words, 64))
    for k in range(40):
        words = random_program(rng, rng.choice([40, 64, 100]))
        regs = None
        if k % 4 == 3:
            regs = [0] + [rng.randrange(1 << 64) for _ in range(31)]
            regs[2], regs[10] = 8192 + 64, 4096 + 8 * rng.randrange(4)
        programs.append(run_program(f"random_{k}", words, 128, word0 if k % 2 else None, regs))
    roms = rom_corpus(rng)
    import subprocess
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    data = dict(version=d.VERSION, reference_head=head, log_ram_words=L, input_segments=INPUT_SEGMENTS, manifest=MANIFEST,
                w_fields=W_FIELDS, programs=programs, rom_rows=roms)
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)  # tests/data/ is not in the repository
    with open(OUT, "w") as fh:
        json.dump(data, fh)
    summary = [(p["name"], len(p["records"]), p["unsat"]["cycle"] if p["unsat"] else None,
                p.get("final", {}).get("cause")) for p in programs]
    print(json.dumps(summary))
    print("rom rows", len(roms), "programs", len(programs))


if __name__ == "__main__":
    main()
