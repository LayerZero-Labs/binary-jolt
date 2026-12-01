#!/usr/bin/env python3
"""The advice guests (tests/fixtures/advice-guests): small RV64 programs that read every doubleword of both of Jolt's
advice regions.

usage: gen_advice_guests.py <out-dir>

Writes <out-dir>/<guest>/{program.elf, program.json, fixture/{trusted_advice.bin, untrusted_advice.bin}}. Each guest
loads every doubleword of the trusted region, then of the untrusted region (ld, ascending), folds each region into
an accumulator acc = rotl(acc, 1) ^ word, stores the two accumulators at output[0..8) and output[8..16), then the
termination word, and halts (`j .`). So Jolt's tracer at 44a878f0 reports, in its outputs and its I/O digest, the
regions as its loads see them: the strings' bytes, 0 past their ends. crates/binary-jolt/tests/j4c_advice.rs
recomputes both from the advice witness's initial words (`jolt_mode::advice::AdviceWitness`) with the honest declared
length, which is below s_U in most guests, so the words from D/8 on are the zero factor's.

The guests (s_T, s_U in bytes; string lengths):
  adv-u-short    s_T 32, s_U 128; |T| 32, |U| 20 (D = 32: words 4..15 of U's region read 0)
  adv-t-first    s_T 256, s_U 64; |T| 100, |U| 9 (trusted first; D = 16)
  adv-tie        s_T 64, s_U 64; |T| 64, |U| 64 (trusted first on a tie; D = s_U)
  adv-min        s_T 8, s_U 8; |T| 5, |U| 3 (n_T = 6; d_U = 3)
  adv-empty      s_T 64, s_U 32; no strings (no C_T, d_U = none: both regions read 0)
  adv-raw1       raw max_untrusted_advice_size 1, |U| 1: s_U = 8 after the rounding (as Jolt's SDK and verifier
                 round), so it proves with D = 8

Uses the assembler and ELF writer of gen_review_elfs.py (same directory).
"""
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_review_elfs as g  # noqa: E402

MC = {"heap_size": 4096, "stack_size": 4096, "max_input_size": 16, "max_output_size": 16}


def string(seed, n):
    """Deterministic bytes, every one nonzero (a zero byte past a string's end must come from the region)."""
    out = b""
    i = 0
    while len(out) < n:
        out += hashlib.sha256(b"j4c advice %d %d" % (seed, i)).digest()
        i += 1
    return bytes(b | 1 for b in out[:n])


def fold_region(a, lo_label, start, end, acc):
    """acc = 0; for each doubleword d in [start, end): acc = rotl(acc, 1) ^ d."""
    a.li(acc, 0)
    if end <= start:
        return
    a.li("a0", start)
    a.li("a1", end)
    a.label(lo_label)
    a.ld("t0", 0, "a0")
    a.slli("t1", acc, 1)
    a.srli("t2", acc, 63)
    a.xor(acc, "t1", "t2")
    a.xor(acc, acc, "t0")
    a.addi("a0", "a0", 8)
    a.b_label(6, "a0", "a1", lo_label)  # bltu a0, a1, loop


def guest(L):
    def gen(a, lay):
        t0, t1 = lay["trusted"], lay["trusted"] + L["t"]
        u0, u1 = lay["untrusted"], lay["untrusted"] + L["u"]
        fold_region(a, "loop_t", t0, t1, "s0")
        fold_region(a, "loop_u", u0, u1, "s1")
        a.li("a2", lay["output"])
        a.sd("s0", 0, "a2")
        a.sd("s1", 8, "a2")
        g.finish(a, lay)
    return gen


GUESTS = {
    # name: (max_trusted, max_untrusted, |T|, |U|)
    "adv-u-short": (32, 128, 32, 20),
    "adv-t-first": (256, 64, 100, 9),
    "adv-tie": (64, 64, 64, 64),
    "adv-min": (8, 8, 5, 3),
    "adv-empty": (64, 32, 0, 0),
    "adv-raw1": (0, 1, 0, 1),
}


def main():
    out = pathlib.Path(sys.argv[1])
    for k, (mt, mu, lt, lu) in GUESTS.items():
        mc = dict(MC, max_trusted_advice_size=mt, max_untrusted_advice_size=mu)
        sizes = {"t": g.a8(mt), "u": g.a8(mu)}
        elf, psize, mc, _, asm = g.make(guest(sizes), mc=mc)
        d = out / k
        (d / "fixture").mkdir(parents=True, exist_ok=True)
        (d / "program.elf").write_bytes(elf)
        (d / "program.json").write_text(json.dumps({"mem_conf": mc}, indent=1) + "\n")
        (d / "fixture" / "trusted_advice.bin").write_bytes(string(1, lt))
        (d / "fixture" / "untrusted_advice.bin").write_bytes(string(2, lu))
        print(f"{k}: {asm.size()} code bytes, program_size {psize:#x}, elf sha256 {hashlib.sha256(elf).hexdigest()}")


if __name__ == "__main__":
    main()
