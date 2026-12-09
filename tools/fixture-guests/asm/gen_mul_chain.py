"""Build the self-checking RV64 full-product chain used by the trace benchmarks."""
import argparse
from pathlib import Path

from gen_review_elfs import Asm, R, RAM, elf


STEPS = (1 << 23) - 8
PRODUCTS_PER_LOOP = 64
LOOP_STEPS = 4 * PRODUCTS_PER_LOOP + 2
# Reserve room for the seed loads, the two result checks and the halt.
ITERATIONS = (STEPS - 40) // LOOP_STEPS
MUL_INSTRUCTIONS = 2 * PRODUCTS_PER_LOOP * ITERATIONS


def generate():
    a = Asm(RAM)
    left, right = 0x243F6A8885A308D3, 0x13198A2E03707344
    a.li("s0", left)
    a.li("s1", right)
    a.li("t0", ITERATIONS)
    setup_steps = a.size() // 4
    a.label("loop")
    for _ in range(PRODUCTS_PER_LOOP):
        a.r(1, R["s1"], R["s0"], 0, R["t1"], 0x33)  # MUL
        a.r(1, R["s1"], R["s0"], 3, R["t2"], 0x33)  # MULHU
        a.xor("s0", "t1", "t2")
        a.add("s1", "s1", "s0")
    a.addi("t0", "t0", -1)
    a.b_label(1, "t0", "zero", "loop")
    after_loop = a.size()
    mask = (1 << 64) - 1
    for _ in range(ITERATIONS * PRODUCTS_PER_LOOP):
        product = left * right
        left = (product & mask) ^ (product >> 64)
        right = (right + left) & mask
    for reg, expected in (("s0", left), ("s1", right)):
        a.li("t1", expected)
        a.b_label(1, reg, "t1", "fail")
    check_steps = (a.size() - after_loop) // 4
    padding = STEPS - setup_steps - ITERATIONS * LOOP_STEPS - check_steps - 1
    assert 0 <= padding < LOOP_STEPS
    for _ in range(padding):
        a.addi("zero", "zero", 0)
    a.w(0x305B)
    a.label("fail")
    a.w(0x00100073)  # EBREAK on an incorrect full product chain
    return elf([(".text", "progbits", RAM, a.bytes(), 6)], RAM)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(generate())
