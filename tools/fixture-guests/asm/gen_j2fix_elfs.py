#!/usr/bin/env python3
"""Fix-round guests: what a review of the specification (J5.3, J5.6 N8/N9) found binary-jolt's executor had to match in
Jolt's tracer at 44a878f0, compared at every step. Only vr40-classes is committed (tests/fixtures/vr40-classes).

usage: gen_j2fix_elfs.py <out-dir>

Writes <out-dir>/<guest>/{program.elf, program.json} and, where needed, <out-dir>/<guest>/fixture/. Uses the
assembler, layout and helpers of gen_review_elfs.py (same directory) and its own ELF writer, which emits section
headers in any order, overlapping, of any type and with a zero file offset.

Guests:
  sec-*        ELF sections, which Jolt applies in section-header order (a later header's bytes win where two
               overlap), both in the runtime image (setup_program: PROGBITS, INIT/FINI/PREINIT_ARRAY with a nonzero
               offset and size) and in the admission image (decode_elf: every section; its linear decode sweep refuses
               ELFs). J2 used to apply the loaded sections in address order.
    sec-data-overlap    two data sections overlapping, the later header at the lower address;
    sec-text-overlap    two executable sections overlapping, the later header at the lower address, entry in it;
    sec-note-over-text  a NOTE section (admission image only) over the text with other decodable bytes: the run
                        executes the text's bytes;
    sec-note-refused    the same with bytes Jolt does not decode: refused (the admission image's sweep);
    sec-hide-ok         an undecodable word after the halt, overlaid by a later data section with a NOP: accepted;
    sec-hide-refused    the same with the data section's header first: the text's bytes win, refused;
    sec-zero-offset     a PROGBITS section with file offset 0 (not loaded at run time; it still sizes the program);
    sec-nobits-over     a NOBITS section over data (no bytes in either image) and an INIT_ARRAY over data (loaded).
  vr40-classes Every instruction class whose Jolt expansion leaves a value in the instruction temporary vr40 (loads,
               stores, rd = x0 rewrites, jumps, shifts, MULH/MULHSU, division, RV64A, CSRs, ECALL/MRET, advice
               loads, compressed forms; ends on C.EBREAK). The per-step state hash commits to vr40, so each step's
               value is compared.
  n8-*         Inlines whose rs3 field is x0 (J5.6 N8): the tracer runs them with rs3 = vr40, the leftover value of
               the previous expansion's first temporary. n8-keyed (BLAKE3_KEYED64 reads its key and writes the hash
               at vr40, set by an LW to the doubleword it loads), n8-secp (SECP256K1_MULQ and GLVR_ADV store at vr40),
               n8-sha (SHA256 with rs3 = x0 does not read it), n8-fault (vr40 misaligned: both abort at that call).
  n9-phantom   A jump into the middle of a 32-bit instruction whose upper half and the next halfword form a
               registered inline word (J5.6 N9): the tracer executes the inline there.
  inl-*        Every one of the 27 inline kinds of Jolt's all-inlines registry (J11.1), one call each with operands
               in .data through registers other than the template's x10..x12: random inputs, Montgomery
               representations above the modulus (grumpkin), a zero divisor, P-256's fake GLV for 0 and above n,
               an aliased BIGINT256_MUL; inl-f-* abort in the tracer (division by zero, a dividend above the
               modulus, a quotient of 2^256 or more, a point off the curve).
  n8-after-ntt NTT64_I32_FORWARD with rs3 != x0 leaves vr40 = a pointer (its last word-window row's doubleword),
               then SECP256K1_MULQ with rs3 = x0 stores its result there.
"""
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_review_elfs as G  # noqa: E402

RAM, R, a8, layout, finish = G.RAM, G.R, G.a8, G.layout, G.finish
MC = dict(G.MC)
SHT = {"progbits": 1, "nobits": 8, "note": 7, "init_array": 14}


class Asm(G.Asm):
    """gen_review_elfs' assembler plus the M, W, shift and compressed encodings these guests use."""

    def op(self, f7, f3, rd, rs1, rs2):
        self.r(f7, R[rs2], R[rs1], f3, R[rd], 0x33)

    def op32(self, f7, f3, rd, rs1, rs2):
        self.r(f7, R[rs2], R[rs1], f3, R[rd], 0x3B)

    def lbu(self, rd, off, rs1):
        self.load(4, rd, off, rs1)

    def lhu(self, rd, off, rs1):
        self.load(5, rd, off, rs1)

    def lwu(self, rd, off, rs1):
        self.load(6, rd, off, rs1)

    def jal(self, rd, label):
        def enc(pc):
            imm = (self.labels[label] - pc) & 0x1FFFFF
            return (((imm >> 20) & 1) << 31 | ((imm >> 1) & 0x3FF) << 21 | ((imm >> 11) & 1) << 20
                    | ((imm >> 12) & 0xFF) << 12 | R[rd] << 7 | 0x6F)
        self.w(enc)

    def c_j(self, label):
        def enc(pc):
            i = (self.labels[label] - pc) & 0xFFF
            bits = (((i >> 11) & 1) << 12 | ((i >> 4) & 1) << 11 | ((i >> 8) & 3) << 9 | ((i >> 10) & 1) << 8
                    | ((i >> 6) & 1) << 7 | ((i >> 7) & 1) << 6 | ((i >> 1) & 7) << 3 | ((i >> 5) & 1) << 2)
            return 0b101 << 13 | bits | 0b01
        self.items.append(("hf", enc))

    def c_jr(self, rs1):
        self.h(0b1000 << 12 | R[rs1] << 7 | 0b10)

    def c_lw(self, rd, off, rs1):  # rd, rs1 in x8..x15; off a multiple of 4 below 128
        self.h(0b010 << 13 | ((off >> 3) & 7) << 10 | (R[rs1] - 8) << 7 | ((off >> 2) & 1) << 6 | ((off >> 6) & 1) << 5
               | (R[rd] - 8) << 2 | 0b00)

    def c_sw(self, rs2, off, rs1):
        self.h(0b110 << 13 | ((off >> 3) & 7) << 10 | (R[rs1] - 8) << 7 | ((off >> 2) & 1) << 6 | ((off >> 6) & 1) << 5
               | (R[rs2] - 8) << 2 | 0b00)

    def c_lwsp(self, rd, off):  # off a multiple of 4 below 256
        self.h(0b010 << 13 | ((off >> 5) & 1) << 12 | R[rd] << 7 | ((off >> 2) & 7) << 4 | ((off >> 6) & 3) << 2 | 0b10)

    def c_swsp(self, rs2, off):
        self.h(0b110 << 13 | ((off >> 2) & 0xF) << 9 | ((off >> 6) & 3) << 7 | R[rs2] << 2 | 0b10)

    def c_ebreak(self):
        self.h(0x9002)

    def fence(self):
        self.w(0x0FF0_000F)

    def inline(self, f7, f3, rs3, rs1, rs2):
        """A Jolt inline word (custom-0): rs3 in the rd field."""
        self.r(f7, R[rs2], R[rs1], f3, R[rs3], 0x0B)

    def bytes(self):
        # gen_review_elfs' two passes, plus "hf": a halfword computed from the label map.
        for final in (False, True):
            pc, out = self.base, bytearray()
            for k, v in self.items:
                if k == "l":
                    self.labels[v] = pc
                elif k == "h":
                    out += struct.pack("<H", v)
                    pc += 2
                elif k == "hf":
                    out += struct.pack("<H", (v(pc) if final else 0) & 0xFFFF)
                    pc += 2
                elif k == "b":
                    out.append(v)
                    pc += 1
                else:
                    out += struct.pack("<I", (v(pc) if final else 0) & 0xFFFFFFFF)
                    pc += 4
        return bytes(out)

    def size(self):
        return sum({"w": 4, "h": 2, "hf": 2, "b": 1}.get(k, 0) for k, _ in self.items)


def elf_raw(sections, entry):
    """ELF64 LE RISC-V executable with the section headers in the given order. sections: dicts with name, type
    ('progbits', 'nobits', 'note', 'init_array'), flags, addr, data (bytes; nobits: size) and optional zero_offset
    (the header's sh_offset is 0, the bytes are not in the file). One PT_LOAD per section with file bytes."""
    names = b"\0" + b"".join(s["name"].encode() + b"\0" for s in sections) + b".shstrtab\0"
    off, placed = 0x1000, []
    for s in sections:
        if s["type"] != "nobits" and not s.get("zero_offset"):
            placed.append(off)
            off = (off + len(s["data"]) + 15) & ~15
        else:
            placed.append(0)
    shstr_off = off
    sh_off = (shstr_off + len(names) + 7) & ~7
    loads = [(s, o) for s, o in zip(sections, placed) if o]
    hdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    hdr += struct.pack("<HHIQQQIHHHHHH", 2, 0xF3, 1, entry, 64, sh_off, 0x5, 64, 56, len(loads), 64, len(sections) + 2,
                       len(sections) + 1)
    phs = b"".join(struct.pack("<IIQQQQQQ", 1, 5 if s["flags"] & 4 else 6, o, s["addr"], s["addr"], len(s["data"]),
                               len(s["data"]), 8) for s, o in loads)
    out = bytearray(hdr + phs)
    for s, o in zip(sections, placed):
        if o:
            out += bytes(o - len(out)) + s["data"]
    out += bytes(shstr_off - len(out)) + names
    out += bytes(sh_off - len(out)) + bytes(64)
    pos = 1
    for s, o in zip(sections, placed):
        size = s["data"] if s["type"] == "nobits" else len(s["data"])
        out += struct.pack("<IIQQQQIIQQ", pos, SHT[s["type"]], s["flags"], s["addr"], o, size, 0, 0, 8, 0)
        pos += len(s["name"]) + 1
    out += struct.pack("<IIQQQQIIQQ", pos, 3, 0, 0, shstr_off, len(names), 0, 0, 1, 0)
    return bytes(out)


def sec(name, typ, addr, data, flags=3, **kw):
    return dict(name=name, type=typ, addr=addr, data=data, flags=flags, **kw)


def assemble(gen, L, base=RAM):
    a = Asm(base)
    gen(a, L)
    return a, a.bytes()


def fixed_size(build, mc=MC):
    """build(L) -> (sections, entry, asm) for a program size; iterate until the size the sections imply is stable."""
    psize = 1 << 16
    for _ in range(8):
        L = layout(mc, psize)
        sections, entry, a = build(L)
        end = max(s["addr"] + (s["data"] if s["type"] == "nobits" else len(s["data"])) for s in sections if s["addr"] >= RAM)
        if end - RAM == psize:
            return elf_raw(sections, entry), psize, mc, None, a
        psize = end - RAM
    raise SystemExit("program size does not converge")


def load_window(a, base_label_or_addr, n, regs=("s0", "s1", "s2", "s3", "s4", "s5")):
    """ld n doublewords from the window into registers (the state hash sees them)."""
    if isinstance(base_label_or_addr, str):
        a.la("t0", base_label_or_addr)
    else:
        a.li("t0", base_label_or_addr)
    for i in range(n):
        a.ld(regs[i], 8 * i, "t0")


# ------------------------------------------------------------------------------------------- section guests
def sec_guests():
    g = {}
    pat = lambda b: bytes([b + k for k in range(8)])  # noqa: E731

    # Two data sections: A at D (8 bytes), then B at D - 4 (8 bytes). Header order: A, B, so B's bytes win on
    # [D, D + 4); in address order A's would.
    def build_dov(L):
        a = Asm(RAM)
        a.la("t0", "win")
        for i in range(3):
            a.ld(("s0", "s1", "s2")[i], 8 * i, "t0")
        finish(a, L)
        while a.size() % 8:
            a.h(0x0001)
        text_end = RAM + a.size()
        d = ((text_end + 15) & ~15) + 8
        a.labels["win"] = d - 8
        code = a.bytes()
        return [sec(".text", "progbits", RAM, code, 6), sec(".dA", "progbits", d, pat(0x10)),
                sec(".dB", "progbits", d - 4, pat(0x40))], RAM, a
    g["sec-data-overlap"] = fixed_size(build_dov)

    # Two executable sections: T1 at RAM + 8 (header first), T2 at RAM (header second, 16 bytes) overlapping T1's
    # first 8 bytes. Entry RAM. The tracer runs T2's bytes on [RAM, RAM + 16), then T1's.
    def build_tov(L):
        t2 = Asm(RAM)
        t2.addi("s3", "zero", 3)
        t2.addi("s4", "zero", 4)
        t2.addi("s0", "zero", 2)   # over T1's first instruction
        t2.addi("s1", "zero", 2)   # over T1's second
        t1 = Asm(RAM + 8)
        t1.addi("s0", "zero", 1)
        t1.addi("s1", "zero", 1)
        t1.addi("s2", "s0", 10)
        finish(t1, L)
        while t1.size() % 8:
            t1.h(0x0001)
        return [sec(".text", "progbits", RAM + 8, t1.bytes(), 6), sec(".text.lo", "progbits", RAM, t2.bytes(), 6)], RAM, t1
    g["sec-text-overlap"] = fixed_size(build_tov)

    # A NOTE section over the text's first instruction (admission image only): its bytes decode (addi s0, x0, 99),
    # the run executes the text's addi s0, x0, 1.
    def build_note(word):
        def build(L):
            a = Asm(RAM)
            a.addi("s0", "zero", 1)
            a.addi("s1", "s0", 1)
            finish(a, L)
            while a.size() % 8:
                a.h(0x0001)
            return [sec(".text", "progbits", RAM, a.bytes(), 6), sec(".note.x", "note", RAM, struct.pack("<I", word), 2)], RAM, a
        return build
    g["sec-note-over-text"] = fixed_size(build_note(99 << 20 | R["s0"] << 7 | 0x13))
    g["sec-note-refused"] = fixed_size(build_note(0x0000_2007))  # flw: Jolt does not decode it

    # An undecodable word after the halt (flw), overlaid by a data section's NOP: header order decides.
    def build_hide(data_first):
        def build(L):
            a = Asm(RAM)
            a.addi("s0", "zero", 5)
            finish(a, L)
            while (a.base + a.size()) % 8:
                a.h(0x0001)
            bad = a.base + a.size()
            a.w(0x0000_2007)
            a.w(0x0000_0013)
            text = sec(".text", "progbits", RAM, a.bytes(), 6)
            nop = sec(".data", "progbits", bad, struct.pack("<I", 0x13), 3)
            return ([nop, text] if data_first else [text, nop]), RAM, a
        return build
    g["sec-hide-ok"] = fixed_size(build_hide(False))
    g["sec-hide-refused"] = fixed_size(build_hide(True))

    # A PROGBITS section with sh_offset 0: decode_elf reads its bytes from the file's start (admission image), the
    # tracer does not load it (setup_program needs a nonzero offset); it sizes the program in both.
    def build_zero(L):
        a = Asm(RAM)
        a.la("t0", "z")
        a.ld("s0", 0, "t0")
        a.ld("s1", 8, "t0")
        finish(a, L)
        while a.size() % 8:
            a.h(0x0001)
        z = RAM + a.size() + 16
        a.labels["z"] = z
        return [sec(".text", "progbits", RAM, a.bytes(), 6),
                sec(".zoff", "progbits", z, bytes(range(1, 33)), 3, zero_offset=True)], RAM, a
    g["sec-zero-offset"] = fixed_size(build_zero)

    # A NOBITS section over the first half of a data section (no bytes in either image: the data stays) and an
    # INIT_ARRAY section over its second half (loaded at run time: it wins).
    def build_nobits(L):
        a = Asm(RAM)
        load_window(a, "d", 4)
        finish(a, L)
        while a.size() % 8:
            a.h(0x0001)
        d = RAM + a.size() + 16
        a.labels["d"] = d
        return [sec(".text", "progbits", RAM, a.bytes(), 6), sec(".data", "progbits", d, bytes(range(0x30, 0x50)), 3),
                sec(".bss", "nobits", d, 16, 3), sec(".init_array", "init_array", d + 16, pat(0x90) * 2, 3)], RAM, a
    g["sec-nobits-over"] = fixed_size(build_nobits)
    return g


# ------------------------------------------------------------------------------------------- vr40 classes
ADVICE_TAPE = bytes([0x81, 0x7F, 0x80, 0xFF, 0x01, 0x80, 0x00, 0x00, 0x00, 0x80, 0xFE, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                     0xFF, 0x7F] + list(range(0x20, 0x40)))
DEV_MC = dict(MC, max_input_size=32, max_output_size=32)
DEV_FIX = {"input.bin": bytes([0x81, 0x82, 0x93, 0xA4, 0xF5, 0x06, 0x77, 0x88, 0x19, 0x2A]) + bytes(range(0xE0, 0xF6)),
           "advice_tape.bin": ADVICE_TAPE}
VALS = [0, 1, 7, 63, 64, 65, -1, -2, -7, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF_8000_0000, 0x8000_0000_0000_0000,
        0x1234_5678_9ABC_DEF0]


def vr40_classes(a, L):
    st = a8(L["stack_end"] + 128) + 256       # a stack scratch area (doubleword aligned)
    a.li("sp", st + 512)
    a.li("a0", st)
    a.li("t0", 0x8877_6655_4433_2211)
    a.sd("t0", 0, "a0")
    a.li("t0", 0xFFEE_DDCC_BBAA_9988)
    a.sd("t0", 8, "a0")
    # Jumps with rd = x0: j, c.j, jalr x0, c.jr (vr40 = the link). jal ra and jalr ra leave vr40.
    a.jal("zero", "j1"); a.label("j1")
    a.c_j("j2"); a.label("j2")
    a.la("t1", "j3"); a.jalr("zero", "t1", 0); a.label("j3")
    a.la("t1", "j4"); a.c_jr("t1"); a.label("j4")
    a.jal("ra", "j5"); a.label("j5")
    # Narrow loads, rd != x0 (vr40 = the doubleword) and rd = x0 (vr40 = the value); LD with rd = x0.
    for f3 in (0, 1, 2, 4, 5, 6):
        for off in (0, 4, 8, 12) if f3 in (2, 6) else (0, 2, 7, 14) if f3 in (0, 4) else (0, 2, 6, 10):
            a.load(f3, "s0", off, "a0")
            a.load(f3, "zero", off, "a0")
    a.ld("zero", 8, "a0")
    a.ld("s1", 0, "a0")
    # Compressed loads and stores (C.LW, C.SW, C.LWSP, C.SWSP).
    a.addi("s1", "a0", 0)
    a.c_lw("a2", 4, "s1"); a.c_lw("a3", 8, "s1")
    a.li("a4", 0x0BAD_F00D)
    a.c_sw("a4", 12, "s1")
    a.c_swsp("a4", 20); a.c_lwsp("a5", 20)
    # Loads from the device (inputs) and narrow stores into RAM and the outputs.
    a.li("a1", L["input"])
    a.lw("s2", 4, "a1"); a.lb("zero", 1, "a1"); a.lhu("s3", 6, "a1"); a.lbu("s4", 9, "a1")
    a.li("t1", 0x1_2345_6789_ABCD)
    for f3, off in ((0, 1), (0, 6), (1, 2), (1, 6), (2, 0), (2, 4)):
        a.store(f3, "t1", off, "a0")
    a.li("a1", L["output"])
    a.sb("t1", 3, "a1"); a.sh("t1", 4, "a1"); a.sw("t1", 8, "a1")
    # Register shifts, M, division (rd != x0; rd = x0 is Jolt's no-op), over value pairs.
    a.li("s5", 0)
    for i, x in enumerate(VALS):
        y = VALS[(i * 5 + 3) % len(VALS)]
        a.li("t2", x)
        a.li("t3", y)
        for f7, f3 in ((0, 1), (0, 5), (0x20, 5), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 0)):
            a.op(f7, f3, "s6", "t2", "t3")
        for f7, f3 in ((0, 1), (0, 5), (0x20, 5), (1, 4), (1, 5), (1, 6), (1, 7), (1, 0)):
            a.op32(f7, f3, "s7", "t2", "t3")
        a.op(1, 4, "zero", "t2", "t3")  # div x0: a no-op, vr40 stays
        a.op(0, 1, "t2", "t2", "t3")    # sll with rd = rs1
    # The division edge cases: by zero, and the most negative value by -1.
    a.li("t2", 0x8000_0000_0000_0000); a.li("t3", -1); a.li("t4", 0)
    for f3 in (4, 5, 6, 7):
        a.op(1, f3, "s6", "t2", "t3"); a.op(1, f3, "s6", "t2", "t4")
        a.op32(1, f3, "s7", "t2", "t3"); a.op32(1, f3, "s7", "t2", "t4")
    a.li("t2", 0xFFFF_FFFF_8000_0000)
    for f3 in (4, 5, 6, 7):
        a.op32(1, f3, "s7", "t2", "t3")
    # RV64A, rd != x0 and rd = x0, word and doubleword, on both words of a doubleword.
    a.li("t5", 0x7654_3210_FEDC_BA98)
    for f5 in (0b00001, 0b00000, 0b00100, 0b01100, 0b01000, 0b10000, 0b10100, 0b11000, 0b11100):
        for wide in (False, True):
            for rd in ("s8", "zero"):
                a.amo(f5, wide, rd, "a0", "t5")
        a.addi("t6", "a0", 4)
        a.amo(f5, False, "s8", "t6", "t5")
    for wide in (False, True):
        for rd in ("s9", "zero"):
            a.lr(wide, rd, "a0"); a.sc(wide, rd, "a0", "t5")   # success
            a.sc(wide, rd, "a0", "t5")                       # failure
    a.addi("t6", "a0", 4)
    a.lr(False, "s9", "t6"); a.sc(False, "s9", "t6", "t5")
    # CSRs: every path of emit_csr_swap / emit_csr_set (mtvec with a reserved MODE, rd = rs1, rs1 = x0, rd = x0).
    a.li("t1", 0x8000_1003); a.li("t2", 0x88)
    for csr in ("mtvec", "mscratch", "mepc", "mcause", "mtval", "mstatus"):
        a.csrrw("s10", csr, "t1"); a.csrrw("zero", csr, "t2"); a.csrrw("zero", csr, "zero")
        a.addi("s11", "t1", 0); a.csrrw("s11", csr, "s11")
        a.csrrs("s10", csr, "t1"); a.csrrs("s10", csr, "zero"); a.csrrs("zero", csr, "t2")
        a.addi("s11", "t2", 0); a.csrrs("s11", csr, "s11")
    # ECALL into a handler that returns with MRET (both leave the link in vr40).
    a.la("t1", "handler"); a.csrrw("zero", "mtvec", "t1")
    a.ecall()
    # Advice loads with rd = x0 and rd != x0 (fixture tape), FENCE, HostIO (no vr40 change), single-row instructions.
    for n in (1, 2, 4, 8):
        a.advice(n, "zero"); a.advice(n, "s2")
    a.fence()
    a.li("a0", 0x1234); a.host_io()
    a.op(1, 0, "s3", "t1", "t2"); a.op(1, 3, "s3", "t1", "t2"); a.addi("zero", "zero", 0)
    a.li("t6", L["termination"]); a.li("t5", 1); a.sb("t5", 0, "t6")   # the termination store (merged doubleword)
    a.label("halt")
    a.c_ebreak()
    a.label("handler")
    a.csrrs("t5", "mepc", "zero"); a.addi("t5", "t5", 4); a.csrrw("zero", "mepc", "t5")
    a.mret()


# ------------------------------------------------------------------------------------------- N8 and N9
KEYED64 = (3, 1)          # BLAKE3_KEYED64_INLINE (funct7, funct3)
SHA256 = (0, 0)
SECP_MULQ, SECP_GLVR = (5, 0), (5, 7)
SECP_P = 0xFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFE_FFFF_FC2F


def words(v, n=4):
    return [(v >> (64 * i)) & 0xFFFF_FFFF_FFFF_FFFF for i in range(n)]


def n8_setup(a, L, ptr_off, misalign=0):
    """Scratch at S: S + ptr_off holds the pointer P = S + 0x100 (+ misalign); an LW from that doubleword leaves
    vr40 = P. Returns S."""
    s = a8(L["stack_end"] + 128) + 512
    a.li("s0", s)
    a.li("t0", s + 0x100 + misalign)
    a.sd("t0", ptr_off, "s0")
    for i, v in enumerate(range(0x11, 0x31)):       # key/state/inputs: 32 doublewords at S + 0x100
        a.li("t1", v * 0x0101_0101_0101_0101)
        a.sd("t1", 0x100 + 8 * i, "s0")
    return s


def n8_keyed(a, L):
    s = n8_setup(a, L, 8)
    a.addi("a1", "s0", 0x40); a.addi("a2", "s0", 0x80)       # left, right (zeros)
    a.lw("t2", 12, "s0")          # vr40 = the doubleword at S + 8 = P
    a.inline(*KEYED64, "zero", "a1", "a2")                    # key and output at vr40 = P
    for i in range(4):
        a.ld(("s1", "s2", "s3", "s4")[i], 0x100 + 8 * i, "s0")
    finish(a, L)


def n8_secp(a, L):
    s = n8_setup(a, L, 16)
    a.addi("a1", "s0", 0x180); a.addi("a2", "s0", 0x1A0)
    for i, w in enumerate(words(SECP_P - 12345) + words(0xDEAD_BEEF_0123_4567_89AB)):
        a.li("t1", w); a.sd("t1", 0x180 + 8 * i, "s0")
    a.lb("t2", 17, "s0")          # vr40 = P
    a.inline(*SECP_MULQ, "zero", "a1", "a2")
    for i in range(4):
        a.ld(("s1", "s2", "s3", "s4")[i], 0x100 + 8 * i, "s0")
    a.addi("t3", "s0", 0x100 + 0x40); a.sd("t3", 24, "s0")
    a.lhu("t2", 26, "s0")         # vr40 = P + 0x40
    a.inline(*SECP_GLVR, "zero", "a1", "zero")
    for i in range(6):
        a.ld(("s5", "s6", "s7", "s8", "s9", "s10")[i], 0x140 + 8 * i, "s0")
    finish(a, L)


def n8_sha(a, L):
    s = n8_setup(a, L, 8)
    a.addi("a1", "s0", 0x100); a.addi("a2", "s0", 0x120)
    a.lw("t2", 8, "s0")
    a.inline(*SHA256, "zero", "a1", "a2")                     # SHA-256 does not read rs3
    for i in range(4):
        a.ld(("s1", "s2", "s3", "s4")[i], 0x100 + 8 * i, "s0")
    finish(a, L)


def n8_fault(a, L):
    n8_setup(a, L, 8, misalign=4)
    a.addi("a1", "s0", 0x40); a.addi("a2", "s0", 0x80)
    a.lw("t2", 8, "s0")           # vr40 = P + 4: not 8-aligned
    a.inline(*KEYED64, "zero", "a1", "a2")
    finish(a, L)


def phantom_pair():
    """(first word, second word, inline word, rs1, rs2): a LUI t3 whose upper half and the next instruction's lower
    half form a KECCAK256_INLINE word (funct7 1, funct3 0, rs3 = x0; it reads only rs1). The second word is a LUI
    too (its low seven bits are the inline's rs2[2:0] and rs1[4:1], which forces rs1 to a4 or a5), with rd != x0,
    and its upper half is the C.NOP that runs after the phantom inline."""
    for rs1 in (R["a4"], R["a5"]):
        for rs2 in range(32):
            w = 1 << 25 | rs2 << 20 | rs1 << 15 | 0 << 12 | 0 << 7 | 0x0B
            lo, hi = w & 0xFFFF, w >> 16
            second = 0x0001 << 16 | hi
            if second & 0x7F != 0x37 or (second >> 7) & 31 in (0, R["s1"], R["t0"], rs1):
                continue
            return lo << 16 | R["t3"] << 7 | 0x37, second, w, rs1, rs2
    raise SystemExit("no phantom pair")


def n9_phantom(a, L):
    lui, second, w, rs1, rs2 = phantom_pair()
    s = a8(L["stack_end"] + 128) + 512
    a.li(G.REGS[rs1], s)          # the Keccak state at rs1 (25 doublewords)
    for i in range(25):
        a.li("t1", (i + 1) * 0x0102_0304_0506_0708)
        a.sd("t1", 8 * i, G.REGS[rs1])
    assert G.REGS[rs1] not in ("t1", "t0", "s1")
    a.addi("s1", "zero", 2)
    a.label("pair")
    a.w(lui)                      # straight through: LUI t3, then the OP-IMM word
    a.w(second)
    a.addi("s1", "s1", -1)
    a.b_label(0, "s1", "zero", "out")
    a.la("t0", "pair")
    a.addi("t0", "t0", 2)
    a.jalr("zero", "t0", 0)       # into the LUI's upper half: the inline word, then C.NOP, then the loop
    a.label("out")
    for i in range(4):
        a.ld(("s2", "s3", "s4", "s5")[i], 8 * i, G.REGS[rs1])
    finish(a, L)


# ------------------------------------------------------------------------------------------- the 27 inlines
import random  # noqa: E402

GRUMPKIN_Q = 0x30644E72E131A029B85045B68181585D2833E84879B9709143E1F593F0000001   # grumpkin Fq (BN254 r)
GRUMPKIN_R = 0x30644E72E131A029B85045B68181585D97816A916871CA8D3C208C16D87CFD47   # grumpkin Fr (BN254 p)
P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
P256_G = (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
          0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
NTT_P = 12289
INL_MC = dict(MC, heap_size=1 << 16)


def le(v, n=4):
    return b"".join(struct.pack("<Q", (v >> (64 * i)) & (2**64 - 1)) for i in range(n))


def i32s(vals):
    return b"".join(struct.pack("<i", v) for v in vals)


def inline_guest(f7, f3, blobs, rs=("a1", "a2", "a3"), ptrs=(), fix=(), rs3_reg=None, after=None):
    """One call of the inline (f7, f3): `blobs` [(name, bytes)] laid out 8-aligned in .data; `ptrs` gives the
    operand registers' blob names (rs1, rs2[, rs3]); `fix` [(blob, offset, target blob)] stores a pointer to a blob
    into another before the call; rs3_reg overrides the rs3 register (e.g. "zero")."""
    data, off = bytearray(), {}
    for name, b in blobs:
        while len(data) % 8:
            data.append(0)
        off[name] = len(data)
        data += b

    def gen(a, L):
        a.la("t0", "data")

        def addr(rd, name):
            a.li("t2", off[name])
            a.add(rd, "t0", "t2")
        for blob, o, target in fix:
            addr("t1", target)
            a.li("t2", off[blob] + o)
            a.add("t2", "t0", "t2")
            a.sd("t1", 0, "t2")
        for reg, name in zip(rs, ptrs):
            addr(reg, name)
        a.inline(f7, f3, rs3_reg or rs[2], rs[0], rs[1])
        if after:
            after(a, L, addr)
        finish(a, L)
    return make(gen, mc=INL_MC, data=bytes(data))


def inline_guests():
    rng = random.Random(0x27)
    r256 = lambda m=2**256: rng.randrange(m)  # noqa: E731
    rnd = lambda n: bytes(rng.randrange(256) for _ in range(n))  # noqa: E731
    g = {}
    # Hashes (native in J2; here for the 27-kind census).
    g["inl-sha256"] = inline_guest(0, 0, [("s", rnd(32)), ("b", rnd(64)), ("c", b"")], ptrs=("s", "b", "c"))
    g["inl-sha256-init"] = inline_guest(0, 1, [("s", rnd(32)), ("b", rnd(64)), ("c", b"")], ptrs=("s", "b", "c"))
    g["inl-keccak"] = inline_guest(1, 0, [("s", rnd(200)), ("b", b""), ("c", b"")], ptrs=("s", "b", "c"))
    g["inl-keccak-absorb"] = inline_guest(1, 1, [("s", rnd(200)), ("b", rnd(136)), ("c", b"")], ptrs=("s", "b", "c"))
    g["inl-blake2"] = inline_guest(2, 0, [("s", rnd(64)), ("b", rnd(128) + le(128, 1) + le(1, 1)), ("c", b"")], ptrs=("s", "b", "c"))
    g["inl-blake3"] = inline_guest(3, 0, [("s", rnd(32)), ("b", rnd(64) + le(5, 1) + le(64 | 11 << 32, 1)), ("c", b"")], ptrs=("s", "b", "c"))
    g["inl-blake3-keyed64"] = inline_guest(3, 1, [("s", rnd(32)), ("b", rnd(32)), ("c", rnd(32))], ptrs=("s", "b", "c"))
    # BIGINT256_MUL, also with the output over the first operand.
    g["inl-bigint256-mul"] = inline_guest(4, 0, [("s", le(r256())), ("b", le(r256())), ("c", bytes(64))], ptrs=("s", "b", "c"))
    g["inl-bigint256-mul-alias"] = inline_guest(4, 0, [("s", le(2**256 - 1) + bytes(32)), ("b", le(2**256 - 1)), ("c", b"")],
                                                ptrs=("s", "b", "s"))
    # secp256k1 (native in J2).
    sp = 2**256 - 2**32 - 977
    for f3, m in ((0, sp), (1, sp), (2, sp), (4, SECP_N), (5, SECP_N), (6, SECP_N)):
        g[f"inl-secp256k1-{f3}"] = inline_guest(5, f3, [("s", le(r256(m))), ("b", le(r256(m) or 1)), ("c", bytes(32))], ptrs=("s", "b", "c"))
    g["inl-secp256k1-glvr"] = inline_guest(5, 7, [("s", le(r256())), ("b", b""), ("c", bytes(48))], ptrs=("s", "b", "c"))
    # grumpkin: Montgomery representations, reduced and not; a zero divisor gives the advice 0.
    for f3, m in ((0, GRUMPKIN_Q), (1, GRUMPKIN_R)):
        g[f"inl-grumpkin-div-{f3}"] = inline_guest(6, f3, [("s", le(r256(m))), ("b", le(r256(m))), ("c", bytes(32))], ptrs=("s", "b", "c"))
        g[f"inl-grumpkin-div-{f3}-unreduced"] = inline_guest(6, f3, [("s", le(2**256 - 1)), ("b", le(m + 5)), ("c", bytes(32))], ptrs=("s", "b", "c"))
        g[f"inl-grumpkin-div-{f3}-zero"] = inline_guest(6, f3, [("s", le(r256(m))), ("b", bytes(32)), ("c", bytes(32))], ptrs=("s", "b", "c"))
    g["inl-grumpkin-glvr"] = inline_guest(6, 2, [("s", le(r256(GRUMPKIN_R))), ("b", b""), ("c", bytes(48))], ptrs=("s", "b", "c"))
    g["inl-grumpkin-glvr-unreduced"] = inline_guest(6, 2, [("s", le(GRUMPKIN_R + 12345)), ("b", b""), ("c", bytes(48))], ptrs=("s", "b", "c"))
    # P-256: reduced operands; the fake-GLV advice for G, for 0 and for a scalar above n.
    for f3, m in ((0, P256_P), (1, P256_P), (2, P256_P), (4, P256_N), (5, P256_N), (6, P256_N)):
        g[f"inl-p256-{f3}"] = inline_guest(7, f3, [("s", le(r256(m))), ("b", le(r256(m) or 1)), ("c", bytes(32))], ptrs=("s", "b", "c"))
    gpt = le(P256_G[0]) + le(P256_G[1])
    for tag, k in (("", r256(P256_N)), ("-zero", 0), ("-above-n", P256_N + 77)):
        g[f"inl-p256-fake-glv{tag}"] = inline_guest(7, 7, [("s", le(k)), ("b", gpt), ("c", bytes(112))], ptrs=("s", "b", "c"))
    # Aborts (both sides stop at the call): P-256 division by zero and by a non-reduced dividend, a quotient above
    # 2^256, a point off the curve, secp256k1 0/0.
    g["inl-f-p256-div-zero"] = inline_guest(7, 2, [("s", le(5)), ("b", bytes(32)), ("c", bytes(32))], ptrs=("s", "b", "c"))
    g["inl-f-p256-div-unreduced"] = inline_guest(7, 6, [("s", le(P256_N)), ("b", le(3)), ("c", bytes(32))], ptrs=("s", "b", "c"))
    g["inl-f-p256-mul-overflow"] = inline_guest(7, 0, [("s", le(2**256 - 1)), ("b", le(2**256 - 1)), ("c", bytes(32))], ptrs=("s", "b", "c"))
    g["inl-f-p256-fake-glv-off-curve"] = inline_guest(7, 7, [("s", le(9)), ("b", le(P256_G[0]) + le(P256_G[0])), ("c", bytes(112))],
                                                      ptrs=("s", "b", "c"))
    g["inl-f-secp256k1-div-zero"] = inline_guest(5, 2, [("s", bytes(32)), ("b", bytes(32)), ("c", bytes(32))], ptrs=("s", "b", "c"))
    # NTT: forward (state at rs1, params [psi, twiddles, p | pinv << 32] at rs2) and the six-product dot
    # (accumulator at rs1, params [6 lhs, 6 rhs, p | pinv << 32] at rs2), rs3 = x0 as the SDK calls them.
    pinv = pow(NTT_P, -1, 2**32)
    coef = lambda: i32s(rng.randrange(-NTT_P + 1, NTT_P) for _ in range(64))  # noqa: E731
    pp = le(NTT_P | pinv << 32, 1)
    g["inl-ntt-forward"] = inline_guest(8, 0, [("st", coef()), ("prm", bytes(16) + pp), ("psi", coef()), ("tw", coef())],
                                        ptrs=("st", "prm"), rs3_reg="zero", fix=[("prm", 0, "psi"), ("prm", 8, "tw")])
    arrays = [(f"l{i}", coef()) for i in range(6)] + [(f"r{i}", coef()) for i in range(6)]
    g["inl-ntt-dot6"] = inline_guest(9, 0, [("acc", i32s(rng.randrange(0, NTT_P) for _ in range(64))), ("prm", bytes(96) + pp)] + arrays,
                                     ptrs=("acc", "prm"), rs3_reg="zero", fix=[("prm", 8 * i, n) for i, (n, _) in enumerate(arrays)])

    # N8 after an inline: NTT64_I32_FORWARD with rs3 != x0 leaves vr40 = the doubleword its last word-window row
    # read (twiddles[0..2], here a pointer to the "out" blob); SECP256K1_MULQ with rs3 = x0 then stores at vr40.
    def mulq_at_vr40(a, L, addr):
        addr("a4", "x")
        addr("a5", "y")
        a.inline(5, 0, "zero", "a4", "a5")
        addr("t3", "out")
        for i in range(4):
            a.ld(("s1", "s2", "s3", "s4")[i], 8 * i, "t3")
    g["n8-after-ntt"] = inline_guest(8, 0, [("st", coef()), ("prm", bytes(16) + pp), ("psi", coef()), ("tw", coef()),
                                            ("x", le(r256(sp))), ("y", le(r256(sp))), ("out", bytes(32))],
                                     ptrs=("st", "prm"), rs3_reg="t4",
                                     fix=[("prm", 0, "psi"), ("prm", 8, "tw"), ("tw", 0, "out")], after=mulq_at_vr40)
    return g


def main():
    out = pathlib.Path(sys.argv[1])
    g = sec_guests()
    g["vr40-classes"] = make(vr40_classes, mc=DEV_MC, fixture=DEV_FIX)
    g["n8-keyed"] = make(n8_keyed)
    g["n8-secp"] = make(n8_secp)
    g["n8-sha"] = make(n8_sha)
    g["n8-fault"] = make(n8_fault)
    g["n9-phantom"] = make(n9_phantom)
    g.update(inline_guests())
    for name, (elf_bytes, psize, mc, fixture, asm) in g.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "program.elf").write_bytes(elf_bytes)
        (d / "program.json").write_text(json.dumps({"mem_conf": mc}, indent=1) + "\n")
        if fixture:
            (d / "fixture").mkdir(exist_ok=True)
            for k, v in fixture.items():
                (d / "fixture" / k).write_bytes(v)
        print(f"{name}: {asm.size()} code bytes, program_size {psize:#x}")


def make(gen, mc=MC, fixture=None, data=b""):
    """gen_review_elfs.make with this module's assembler."""
    G.Asm, saved = Asm, G.Asm
    try:
        return G.make(gen, mc=mc, fixture=fixture, data=data)
    finally:
        G.Asm = saved


if __name__ == "__main__":
    main()
