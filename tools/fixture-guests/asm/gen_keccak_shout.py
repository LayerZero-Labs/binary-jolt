"""Generate a Keccak-256 chain using the read-only Keccak-f result pointer."""
import argparse
import json
from pathlib import Path

from gen_review_elfs import MC, R, make


def generate(out, count, duplicate=False, control=False, padding_stores=False):
    calls = count * (2 if duplicate else 1)
    config = dict(MC, max_input_size=0, max_output_size=32,
                  max_untrusted_advice_size=512 << (calls - 1).bit_length())

    def program(a, layout, cpu_only=False):
        a.la("a0", "data")
        a.li("t0", count)
        if cpu_only:
            a.li("a1", layout["untrusted"] - 256)
        if padding_stores:
            a.li("t2", 1)
            a.slli("t3", "t2", 63)
        a.label("hash")
        if padding_stores:
            for lane in range(4, 25):
                a.sd({4: "t2", 16: "t3"}.get(lane, "zero"), 8 * lane, "a0")
        if duplicate:
            a.addi("a2", "a0", 200)
            for offset in range(0, 200, 8):
                a.ld("t1", offset, "a0")
                a.sd("t1", offset, "a2")
            # Distinct address, repeated input, and rd aliases rs1.
            a.r(1, 0, R["a2"], 2, R["a2"], 0x0B)
        if cpu_only:
            # Match the 30-row call. Read the same 25 RAM words and consume
            # the prefilled output. This control proves only CPU execution.
            a.addi("a1", "a1", 512)
            for _ in range(3):
                a.addi("zero", "zero", 0)
            for offset in range(0, 200, 8):
                a.ld("t4", offset, "a0")
            a.addi("a1", "a1", 0)
        else:
            a.r(1, 0, R["a0"], 2, R["a1"], 0x0B)
        for offset in range(0, 32, 8):
            a.ld("t1", offset, "a1")
            a.sd("t1", offset, "a0")
        a.addi("t0", "t0", -1)
        a.b_label(1, "t0", "zero", "hash")
        a.li("a2", layout["output"])
        for offset in range(0, 32, 8):
            a.ld("t1", offset, "a1")
            a.sd("t1", offset, "a2")
        a.w(0x305B)

    state = bytearray(400 if duplicate else 200)
    state[32], state[135] = 1, 128
    elf, *_ = make(program, config, data=bytes(state))
    out.mkdir(parents=True, exist_ok=True)
    (out / "program.elf").write_bytes(elf)
    if control:
        if duplicate:
            raise ValueError("CPU control uses the single-call chain")
        twin, *_ = make(lambda a, l: program(a, l, True), config, data=bytes(state))
        (out / "cpu-control.elf").write_bytes(twin)
    (out / "program.json").write_text(json.dumps({"mem_conf": config}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hashes", type=int, required=True)
    parser.add_argument("--duplicate", action="store_true")
    parser.add_argument("--cpu-control", action="store_true")
    parser.add_argument("--padding-stores", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.hashes * (2 if args.duplicate else 1) <= 2**20:
        parser.error("the guest I/O window fits 1 to 1048576 calls with this layout")
    generate(args.out, args.hashes, args.duplicate, args.cpu_control, args.padding_stores)
