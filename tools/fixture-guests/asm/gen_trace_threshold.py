"""Generate the RV64 guest that crosses the PR #59 trace commitment boundary.

Run `python3 gen_trace_threshold.py OUT` and pass OUT to `e2e_bench --guest`.
"""

import argparse
import json
from pathlib import Path

from gen_review_elfs import MC, R, make


def multiply_loop(asm, addresses):
    asm.li("t0", 12_288)
    asm.li("t1", 17)
    asm.li("t2", addresses["untrusted"])
    asm.ld("a0", 0, "t2")
    asm.label("repeat")
    asm.r(1, R["t1"], R["a0"], 0, R["a0"], 0x33)  # mul a0, a0, t1
    asm.addi("a0", "a0", 7)
    asm.addi("t0", "t0", -1)
    asm.b_label(1, "t0", "zero", "repeat")
    asm.li("t2", addresses["output"])
    asm.sd("a0", 0, "t2")
    asm.w(0x0000305B)  # jolt.success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    fixture = out / "fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    config = dict(MC, max_input_size=0, max_output_size=8, max_untrusted_advice_size=1 << 18)
    (out / "program.elf").write_bytes(make(multiply_loop, config)[0])
    (out / "program.json").write_text(json.dumps({"mem_conf": config}))
    (fixture / "untrusted_advice.bin").write_bytes(bytes((33 * i + 1) & 255 for i in range(192 * 1024)))
