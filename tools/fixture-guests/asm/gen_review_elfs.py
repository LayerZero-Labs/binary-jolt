#!/usr/bin/env python3
"""Review guests: small RV64 programs that probe Jolt's execution environment (EEI) at the Jolt pin; also the
assembler, layout and ELF writer gen_j2fix_elfs.py and gen_advice_guests.py use.

usage: gen_review_elfs.py <out-dir>

Writes <out-dir>/<guest>/{program.elf, program.json} and, where a guest needs one, <out-dir>/<guest>/fixture/
(input.bin, trusted_advice.bin, untrusted_advice.bin, advice_tape.bin). Each guest was run through Jolt's tracer at
44a878f0 and binary-jolt's executor, and the per-step states compared. None of these guests is committed; the
assembler and ELF writer build the committed advice guests and vr40-classes (see tools/fixture-guests/README.md).
The fix-round guests below came later (see FIX_GUESTS), with byte items in the assembler, branches to labels and the
advice tape in fixtures; the x-* guests, divergences found in review, are expected to match.

Guests:
  lrsc           LR/SC reservation policy (Jolt's specs/m-mode-trap-csr-semantics.md "LR/SC" tests and more):
                 width, address, most recent LR, SC invalidation, survival across ECALL/MRET, AMOs and plain stores
                 between LR and SC, rd = x0, aliasing. Memory is loaded back into registers after every SC so the
                 per-step state hash (registers and CSRs) sees every memory effect.
  device         Jolt's device and layout: inputs and advice reads, narrow output stores (the doubleword is
                 rewritten), termination store ignored, a byte store at panic+3 sets the panic flag, reads below the
                 I/O region, a JALR rd = rs1 self-target that escapes the stall rule, EBREAK as the halt.
  advice         VirtualHostIO advice writes (RAM and I/O sources, len 0, unreadable range ignored), AdviceLB/LH/LW/LD
                 sign extension, AdviceLB x0, VirtualRev8W, VirtualAssertEQ imm 0 (equal) and imm != 0 (spoil).
  f-*            Guests that end in a fault (Jolt's tracer panics): the step at which both stop is compared.
  x-*            Three review findings, where binary-jolt's executor diverged before the fix round.

Fix-round guests:
  smc            Self-modifying code: a later instruction overwritten before it runs, a loop body rewritten between
                 iterations, a compressed parcel patched with SH, a store of unchanged code bytes, and the upper half
                 of a 4-byte instruction that starts 2 bytes before the stored doubleword.
  heap-code      Code written to the heap runs (fetched from memory): a 4-byte instruction across a page boundary
                 (the tracer's byte-wise fetch) and compressed ones.
  io-code        Code in the input region below RAM_START runs (the tracer fetches device bytes).
  advice-tape    A pre-filled advice tape (fixture advice_tape.bin) read by AdviceLD/LW/LH/LB, then an appended write.
  advice-pass1/2 The SDK's two passes: pass 1 writes advice (its tape is the run's --advice-tape-out), pass 2 reads
                 it from advice_tape.bin and checks it with VirtualAssertEQ imm 0.
  ok-zero-pad    Zero padding and a CSR Jolt does not model after the halt: decode_elf accepts the ELF.
  f-fetch-*      Fetches the tracer panics on (heap end, past the RAM, above io_end, a peripheral, a zero parcel).
  r-*            ELFs Jolt refuses (decode_elf): an undecodable parcel never executed, an odd-length text, a text
                 ending inside a 4-byte instruction. Both sides refuse.
"""
import json
import pathlib
import struct
import sys

RAM = 0x8000_0000
REGS = "zero ra sp gp tp t0 t1 t2 s0 s1 a0 a1 a2 a3 a4 a5 a6 a7 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 t3 t4 t5 t6".split()
R = {n: i for i, n in enumerate(REGS)}
CSR = {"mstatus": 0x300, "mtvec": 0x305, "mscratch": 0x340, "mepc": 0x341, "mcause": 0x342, "mtval": 0x343}
ADVICE_WRITE = 0xADBABE


def a8(v):
    return (v + 7) & ~7


def layout(mc, program_size):
    """Jolt's MemoryLayout::try_new (common/src/jolt_device.rs at 44a878f0), re-derived here."""
    t, u, i, o = (a8(mc[k]) for k in ("max_trusted_advice_size", "max_untrusted_advice_size", "max_input_size", "max_output_size"))
    st, hp = a8(mc["stack_size"]), a8(mc["heap_size"])
    words = (i + t + u + o + 16) // 8
    p2 = 1
    while p2 < words:
        p2 *= 2
    io_start = RAM - 8 * p2
    if t >= u:
        ts, us = io_start, io_start + t
    else:
        us, ts = io_start, io_start + u
    input_start = max(ts + t, us + u)
    output_start = input_start + i
    panic = output_start + o
    stack_end = RAM + program_size
    return dict(trusted=ts, untrusted=us, input=input_start, output=output_start, panic=panic, termination=panic + 8,
                io_end=panic + 16, io_start=io_start, stack_end=stack_end, heap_end=stack_end + 128 + st + hp)


class Asm:
    """Two-pass assembler: instructions are closures of (pc) -> word, labels resolve on the second pass."""

    def __init__(self, base):
        self.base, self.items, self.labels = base, [], {}

    def label(self, n):
        self.items.append(("l", n))

    def w(self, f):
        self.items.append(("w", f if callable(f) else (lambda pc, v=f: v)))

    def h(self, v):
        self.items.append(("h", v))

    def byte(self, v):
        self.items.append(("b", v))

    def size(self):
        return sum({"w": 4, "h": 2, "b": 1}.get(k, 0) for k, _ in self.items)

    def bytes(self):
        for final in (False, True):
            pc, out = self.base, bytearray()
            for k, v in self.items:
                if k == "l":
                    self.labels[v] = pc
                elif k == "h":
                    out += struct.pack("<H", v)
                    pc += 2
                elif k == "b":
                    out.append(v)
                    pc += 1
                else:
                    out += struct.pack("<I", (v(pc) if final else 0) & 0xFFFFFFFF)
                    pc += 4
        return bytes(out)

    # --- encodings (RISC-V unprivileged spec, chapter "RV32/64G Instruction Set Listings") ---
    def r(self, f7, rs2, rs1, f3, rd, op):
        self.w(f7 << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op)

    def i(self, imm, rs1, f3, rd, op):
        self.w((imm & 0xFFF) << 20 | rs1 << 15 | f3 << 12 | rd << 7 | op)

    def s(self, imm, rs2, rs1, f3, op=0x23):
        self.w(((imm >> 5) & 0x7F) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12 | (imm & 31) << 7 | op)

    def b(self, imm, rs2, rs1, f3, op=0x63):
        imm &= 0x1FFF
        self.w(((imm >> 12) & 1) << 31 | ((imm >> 5) & 0x3F) << 25 | rs2 << 20 | rs1 << 15 | f3 << 12
               | ((imm >> 1) & 0xF) << 8 | ((imm >> 11) & 1) << 7 | op)

    def b_label(self, f3, rs1, rs2, label):
        """A branch to a label."""
        def enc(pc):
            imm = (self.labels[label] - pc) & 0x1FFF
            return (((imm >> 12) & 1) << 31 | ((imm >> 5) & 0x3F) << 25 | R[rs2] << 20 | R[rs1] << 15 | f3 << 12
                    | ((imm >> 1) & 0xF) << 8 | ((imm >> 11) & 1) << 7 | 0x63)
        self.w(enc)

    def addi(self, rd, rs1, imm):
        self.i(imm, R[rs1], 0, R[rd], 0x13)

    def slli(self, rd, rs1, sh):
        self.i(sh, R[rs1], 1, R[rd], 0x13)

    def srli(self, rd, rs1, sh):
        self.i(sh, R[rs1], 5, R[rd], 0x13)

    def add(self, rd, rs1, rs2):
        self.r(0, R[rs2], R[rs1], 0, R[rd], 0x33)

    def xor(self, rd, rs1, rs2):
        self.r(0, R[rs2], R[rs1], 4, R[rd], 0x33)

    def lui(self, rd, imm20):
        self.w((imm20 & 0xFFFFF) << 12 | R[rd] << 7 | 0x37)

    def li(self, rd, v):
        """Any 64-bit constant: build it 11 bits at a time (lui/addi for the top 32-bit chunk when it fits)."""
        v &= (1 << 64) - 1
        sv = v - (1 << 64) if v >> 63 else v
        if -2048 <= sv < 2048:
            self.addi(rd, "zero", sv)
            return
        lo = ((sv & 0xFFF) ^ 0x800) - 0x800
        if -(1 << 31) <= sv - lo < (1 << 31):
            self.lui(rd, ((sv - lo) >> 12) & 0xFFFFF)
            if lo:
                self.addi(rd, rd, lo)
            return
        self.li(rd, v >> 32)
        # shift in the low 32 bits as 11 + 11 + 10 bits of positive immediates
        lo32 = v & 0xFFFFFFFF
        self.slli(rd, rd, 11)
        self.addi(rd, rd, (lo32 >> 21) & 0x7FF)
        self.slli(rd, rd, 11)
        self.addi(rd, rd, (lo32 >> 10) & 0x7FF)
        self.slli(rd, rd, 10)
        self.addi(rd, rd, lo32 & 0x3FF)

    def la(self, rd, label):
        def hi(pc):
            d = self.labels[label] - pc
            lo = ((d & 0xFFF) ^ 0x800) - 0x800
            return (((d - lo) >> 12) & 0xFFFFF) << 12 | R[rd] << 7 | 0x17

        def lo(pc):
            d = self.labels[label] - (pc - 4)
            return ((((d & 0xFFF) ^ 0x800) - 0x800) & 0xFFF) << 20 | R[rd] << 15 | R[rd] << 7 | 0x13
        self.w(hi)
        self.w(lo)

    def auipc(self, rd, imm20):
        self.w((imm20 & 0xFFFFF) << 12 | R[rd] << 7 | 0x17)

    def jalr(self, rd, rs1, imm):
        self.i(imm, R[rs1], 0, R[rd], 0x67)

    def j_self(self):
        self.w(0x6F)

    def load(self, f3, rd, off, rs1):
        self.i(off, R[rs1], f3, R[rd], 0x03)

    def ld(self, rd, off, rs1):
        self.load(3, rd, off, rs1)

    def lw(self, rd, off, rs1):
        self.load(2, rd, off, rs1)

    def lh(self, rd, off, rs1):
        self.load(1, rd, off, rs1)

    def lb(self, rd, off, rs1):
        self.load(0, rd, off, rs1)

    def store(self, f3, rs2, off, rs1):
        self.s(off, R[rs2], R[rs1], f3)

    def sb(self, rs2, off, rs1):
        self.store(0, rs2, off, rs1)

    def sh(self, rs2, off, rs1):
        self.store(1, rs2, off, rs1)

    def sw(self, rs2, off, rs1):
        self.store(2, rs2, off, rs1)

    def sd(self, rs2, off, rs1):
        self.store(3, rs2, off, rs1)

    def amo(self, f5, wide, rd, rs1, rs2="zero"):
        self.w(f5 << 27 | R[rs2] << 20 | R[rs1] << 15 | (3 if wide else 2) << 12 | R[rd] << 7 | 0x2F)

    def lr(self, wide, rd, rs1):
        self.amo(0b00010, wide, rd, rs1)

    def sc(self, wide, rd, rs1, rs2):
        self.amo(0b00011, wide, rd, rs1, rs2)

    def csrrw(self, rd, csr, rs1):
        self.i(CSR[csr], R[rs1], 1, R[rd], 0x73)

    def csrrs(self, rd, csr, rs1):
        self.i(CSR[csr], R[rs1], 2, R[rd], 0x73)

    def ecall(self):
        self.w(0x73)

    def ebreak(self):
        self.w(0x0010_0073)

    def mret(self):
        self.w(0x3020_0073)

    # Jolt's 0x5B instructions (tracer/src/instruction/mod.rs decode at 44a878f0)
    def advice(self, nbytes, rd):
        f7 = {1: 0, 2: 1, 4: 2, 8: 3}[nbytes]
        self.r(f7, 0, 0, 0, R[rd], 0x5B)

    def rev8w(self, rd, rs1):
        self.r(5, 0, R[rs1], 0, R[rd], 0x5B)

    def assert_eq(self, rs1, rs2, imm):
        self.b(imm, R[rs2], R[rs1], 1, op=0x5B)

    def host_io(self):
        self.w(2 << 12 | 0x5B)


def elf(sections, entry):
    """ELF64 LE RISC-V executable. sections: [(name, kind, addr, data-or-size, flags)], kind 'progbits'/'nobits'."""
    names = b"\0" + b"".join(n.encode() + b"\0" for n, *_ in sections) + b".shstrtab\0"
    off = 0x1000
    placed = []
    for name, kind, addr, data, flags in sections:
        if kind == "progbits":
            placed.append((name, kind, addr, data, flags, off))
            off = (off + len(data) + 15) & ~15
        else:
            placed.append((name, kind, addr, data, flags, 0))
    shstr_off = off
    sh_off = (shstr_off + len(names) + 7) & ~7
    nph = len(sections)
    hdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    hdr += struct.pack("<HHIQQQIHHHHHH", 2, 0xF3, 1, entry, 64, sh_off, 0x5, 64, 56, nph, 64, len(sections) + 2,
                       len(sections) + 1)
    phs = b""
    for name, kind, addr, data, flags, foff in placed:
        filesz = len(data) if kind == "progbits" else 0
        memsz = len(data) if kind == "progbits" else data
        pflags = 5 if flags & 4 else 6
        phs += struct.pack("<IIQQQQQQ", 1, pflags, foff, addr, addr, filesz, memsz, 8)
    out = bytearray(hdr + phs)
    for name, kind, addr, data, flags, foff in placed:
        if kind == "progbits":
            out += bytes(foff - len(out)) + data
    out += bytes(shstr_off - len(out)) + names
    out += bytes(sh_off - len(out))
    out += bytes(64)
    pos = 1
    for name, kind, addr, data, flags, foff in placed:
        size = len(data) if kind == "progbits" else data
        out += struct.pack("<IIQQQQIIQQ", pos, 1 if kind == "progbits" else 8, flags, addr, foff, size, 0, 0, 8, 0)
        pos += len(name) + 1
    out += struct.pack("<IIQQQQIIQQ", pos, 3, 0, 0, shstr_off, len(names), 0, 0, 1, 0)
    return bytes(out)


MC = {"heap_size": 4096, "stack_size": 4096, "max_input_size": 64, "max_output_size": 64, "max_trusted_advice_size": 0,
      "max_untrusted_advice_size": 0}


def make(gen, mc=MC, fixture=None, data=b"", bss=0, data_gap=None, pad=True):
    """Assemble `gen(a, L)` until the program size it implies is stable. Text at RAM; .data (label `data`) 16-aligned
    after the text, or at text_end + data_gap; .bss 8-aligned after that."""
    psize = 1 << 20
    for _ in range(6):
        a = Asm(RAM)
        gen(a, layout(mc, psize))
        while pad and a.size() % 8:
            a.h(0x0001)  # c.nop after the halt, never executed: an 8-aligned program size
        text_end = RAM + a.size()
        data_addr = text_end + data_gap if data_gap is not None else (text_end + 15) & ~15
        a.labels["data"] = data_addr
        end = text_end
        secs = []
        if data:
            secs.append((".data", "progbits", data_addr, data, 3))
            end = data_addr + len(data)
        if bss:
            bss_addr = (end + 7) & ~7
            secs.append((".bss", "nobits", bss_addr, bss, 3))
            end = bss_addr + bss
        new = end - RAM
        if new == psize:
            code = a.bytes()
            assert len(code) == text_end - RAM
            return elf([(".text", "progbits", RAM, code, 6)] + secs, RAM), psize, mc, fixture, a
        psize = new
    raise SystemExit("program size does not converge")


def finish(a, L):
    """Termination store, then the `j .` halt."""
    a.li("t6", L["termination"])
    a.li("t5", 1)
    a.sb("t5", 0, "t6")
    a.j_self()


# ------------------------------------------------------------------------------------------------ guests
def lrsc(a, L):
    D = a8(L["stack_end"] + 128) + 64  # a stack doubleword (8-aligned, above the canary)
    a.li("a0", D)                  # A
    a.addi("a1", "a0", 4)          # A + 4
    a.addi("a2", "a0", 8)          # A + 8
    a.li("t0", 0x1111_2222_3333_4444)
    a.sd("t0", 0, "a0")
    a.sd("t0", 8, "a0")
    a.li("t1", 0x5555_6666)
    a.li("t2", 0x7777_8888_9999_AAAA)

    def obs(r1="s2", r2="s3"):
        a.ld(r1, 0, "a0")
        a.ld(r2, 8, "a0")

    # 1. lr.w / sc.w same address: success (rd 0), the word is written.
    a.lr(False, "s0", "a0"); a.sc(False, "s1", "a0", "t1"); obs()
    # 2. sc.w without a reservation: fails (rd 1), memory unchanged.
    a.sc(False, "s1", "a0", "t2"); obs()
    # 3. a second sc.w fails: sc invalidates.
    a.lr(False, "s0", "a0"); a.sc(False, "s1", "a0", "t1"); a.sc(False, "s4", "a0", "t2"); obs()
    # 4. lr.d then sc.w at the same address: succeeds (Jolt: LR.D sets both reservations).
    a.lr(True, "s0", "a0"); a.sc(False, "s1", "a0", "t2"); obs()
    # 5. lr.d A then sc.w A+4: fails (elsewhere in the reservation set). An 8-byte granule would succeed.
    a.lr(True, "s0", "a0"); a.sc(False, "s1", "a1", "t2"); obs()
    # 6. lr.w then sc.d at the same address: fails (word reservation does not cover a doubleword SC).
    a.lr(False, "s0", "a0"); a.sc(True, "s1", "a0", "t2"); obs()
    # 7. lr.w A+4 then sc.w A: fails (address); then lr.w A+4, sc.w A+4: succeeds, upper word only.
    a.lr(False, "s0", "a1"); a.sc(False, "s1", "a0", "t1"); obs()
    a.lr(False, "s0", "a1"); a.sc(False, "s1", "a1", "t1"); obs()
    # 8. sc pairs with the most recent lr: lr A, lr A+8, sc A fails; lr A, lr A+8, sc A+8 succeeds.
    a.lr(True, "s0", "a0"); a.lr(True, "s5", "a2"); a.sc(True, "s1", "a0", "t2"); obs()
    a.lr(True, "s0", "a0"); a.lr(True, "s5", "a2"); a.sc(True, "s1", "a2", "t2"); obs()
    # 9. lr.d / sc.d: success.
    a.lr(True, "s0", "a0"); a.sc(True, "s1", "a0", "t1"); obs()
    # 10. a plain store and an AMO between lr and sc leave the reservation (Jolt clears it only on SC).
    a.lr(False, "s0", "a0"); a.sw("t2", 0, "a0"); a.amo(0b00000, False, "s6", "a0", "t1"); a.sc(False, "s1", "a0", "t1"); obs()
    a.lr(True, "s0", "a0"); a.sd("t2", 0, "a0"); a.amo(0b00001, True, "s6", "a0", "t1"); a.sc(True, "s1", "a0", "t2"); obs()
    # 11. lr.w with rd = x0, then sc.w with rd = x0: the store happens.
    a.lr(False, "zero", "a0"); a.sc(False, "zero", "a0", "t2"); obs()
    # 12. aliasing: sc.w rd = rs2, sc.d rd = rs1 (the address register is read before rd is written).
    a.addi("t3", "t1", 0)
    a.lr(False, "s0", "a0"); a.sc(False, "t3", "a0", "t3"); obs()
    a.addi("t4", "a0", 0)
    a.lr(True, "s0", "t4"); a.sc(True, "t4", "t4", "t2"); obs()
    # 13. lr.w at A+4 sign-extends the upper word; lr.d A then sc.d A+8 fails.
    a.li("t0", -2)
    a.sw("t0", 4, "a0"); a.lr(False, "s7", "a1")
    a.lr(True, "s0", "a0"); a.sc(True, "s1", "a2", "t1"); obs()
    # 14. the reservation survives an ECALL / MRET round trip (mtvec -> handler: mepc += 4, mret).
    a.la("t0", "handler")
    a.csrrw("zero", "mtvec", "t0")
    a.lr(False, "s0", "a0"); a.ecall(); a.sc(False, "s1", "a0", "t1"); obs()
    a.lr(True, "s0", "a0"); a.ecall(); a.sc(True, "s1", "a0", "t2"); obs()
    # 15. a sc that fails after the handler's own lr/sc consumed the reservation.
    a.lr(False, "s0", "a0"); a.li("a5", 1); a.ecall(); a.sc(False, "s1", "a0", "t1"); obs()
    a.li("a5", 0)
    # 16. every AMO kind, word and doubleword, on the reservation's word (values observed).
    for f5 in (0b00000, 0b00001, 0b00100, 0b01100, 0b01000, 0b10000, 0b10100, 0b11000, 0b11100):
        for wide in (False, True):
            a.amo(f5, wide, "s8", "a0", "t2"); obs("s9", "s10")
    finish(a, L)
    a.label("handler")
    a.csrrs("t5", "mepc", "zero")
    a.addi("t5", "t5", 4)
    a.csrrw("zero", "mepc", "t5")
    # a5 != 0: the handler does its own lr.d / sc.d on A + 8 (consumes the guest's reservation).
    a.b(12, R["zero"], R["a5"], 0)  # beq a5, zero, +12
    a.lr(True, "t6", "a2")
    a.sc(True, "t6", "a2", "t6")
    a.mret()


def device(a, L):
    a.li("a0", L["input"]); a.ld("s0", 0, "a0"); a.lw("s1", 4, "a0"); a.lb("s2", 7, "a0")
    a.li("a1", L["trusted"]); a.ld("s3", 0, "a1"); a.lh("s4", 2, "a1")
    a.li("a2", L["untrusted"]); a.ld("s5", 0, "a2"); a.ld("s6", 24, "a2")
    a.li("a3", L["output"]); a.li("t0", 0x2A); a.sb("t0", 1, "a3"); a.ld("s7", 0, "a3")
    a.li("t0", 0xBEEF); a.sh("t0", 10, "a3"); a.ld("s8", 8, "a3")
    a.li("t0", -7); a.sw("t0", 20, "a3"); a.ld("s9", 16, "a3")
    a.li("a4", L["termination"]); a.ld("s10", 0, "a4"); a.li("t0", 1); a.sb("t0", 0, "a4"); a.ld("s10", 0, "a4")
    a.li("a5", L["panic"]); a.ld("s11", 0, "a5")
    a.sb("zero", 3, "a5")          # a byte store of 0 at panic + 3: the doubleword rewrite stores at `panic`
    a.ld("t3", 0, "a5")
    a.li("a6", 0x4000_0000); a.ld("t4", 0, "a6")   # below the I/O region, above the emulator peripherals
    a.li("a6", 0x1000); a.ld("t5", 0, "a6")        # below the first peripheral (dtb 0x1020)
    # JALR with rd = rs1 to its own PC: the link differs, so the tracer does not stop.
    a.auipc("t0", 0)
    a.addi("t0", "t0", 8)
    a.jalr("t0", "t0", 0)
    a.addi("t6", "t0", 1)
    a.ebreak()


def advice_guest(a, L):
    a.la("a1", "data")
    a.li("a0", ADVICE_WRITE); a.li("a2", 15); a.host_io()
    a.advice(1, "s0"); a.advice(2, "s1"); a.advice(4, "s2"); a.advice(8, "s3")
    a.li("a2", 4); a.host_io()
    a.advice(1, "zero"); a.advice(2, "s4"); a.advice(1, "s5")
    # an unreadable range (between io_end and RAM) and a zero-length call are ignored
    a.li("t0", L["io_end"] + 8); a.addi("t1", "a1", 0); a.addi("a1", "t0", 0); a.li("a2", 4); a.host_io()
    a.addi("a1", "t1", 0); a.li("a2", 0); a.host_io()
    # an advice write from the input region (the device)
    a.li("a1", L["input"] + 3); a.li("a2", 8); a.host_io(); a.advice(8, "s6")
    # another call id (cycle marker / print ids are not ADVICE_WRITE): nothing happens to the tape
    a.li("a0", 0x1234); a.host_io()
    a.rev8w("s7", "s3"); a.rev8w("s8", "s6")
    a.addi("t0", "s3", 0); a.assert_eq("t0", "s3", 0)    # check_advice: equal, passes
    a.assert_eq("s3", "s6", 2)                           # spoil_proof: unequal, the tracer warns and continues
    a.addi("s9", "s9", 1)
    finish(a, L)


ADV_BUF = bytes([0x80, 0xFE, 0xFF, 0x01, 0x00, 0x00, 0x80, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x91,
                 0x7F, 0x80, 0x00, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00])


PASS_ADVICE = bytes(range(0xA0, 0xB8))
PREFILLED_TAPE = bytes([0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x91, 0x01, 0x02, 0x03, 0x84, 0x05, 0x86, 0xF7])


def fix_guests(dev_mc):
    """The fix-round guests (see the module documentation)."""
    g = {}

    def smc(a, L):
        # 1. A later instruction overwritten before it runs: addi s0, x0, 1 becomes addi s0, x0, 42.
        a.la("t0", "p1")
        a.li("t1", 42 << 20 | R["s0"] << 7 | 0x13)
        a.sw("t1", 0, "t0")
        a.label("p1")
        a.addi("s0", "zero", 1)
        # 2. A loop body rewritten between iterations: addi s1, s1, 1, then addi s1, s1, 100 (s1 = 101).
        a.addi("s1", "zero", 0)
        a.addi("t2", "zero", 2)
        a.label("p2")
        a.addi("s1", "s1", 1)
        a.la("t0", "p2")
        a.li("t1", 100 << 20 | R["s1"] << 15 | R["s1"] << 7 | 0x13)
        a.sw("t1", 0, "t0")
        a.addi("t2", "t2", -1)
        a.b_label(1, "t2", "zero", "p2")
        # 3. A compressed parcel patched with SH: c.nop becomes c.li a0, 7.
        a.la("t0", "p3")
        a.li("t1", 0x451D)
        a.sh("t1", 0, "t0")
        a.label("p3")
        a.h(0x0001)
        a.h(0x0001)
        # 4. A store of unchanged code bytes (p1's word read and written back).
        a.la("t0", "p1")
        a.lw("t3", 0, "t0")
        a.sw("t3", 0, "t0")
        # 5. A 4-byte instruction at 6 mod 8 whose upper half is in the next doubleword: an SH there turns
        #    addi s2, x0, 5 into addi s2, x0, 77.
        a.la("t0", "p5")
        a.li("t1", 77 << 4)
        a.sh("t1", 2, "t0")
        while (a.base + a.size()) % 8 != 6:
            a.h(0x0001)
        a.label("p5")
        a.addi("s2", "zero", 5)
        finish(a, L)
    g["smc"] = make(smc)

    def heap_code(a, L):
        heap_start = L["heap_end"] - a8(MC["heap_size"])
        assert heap_start & 0xFFF, "the heap must not start on a page boundary"
        p = (heap_start | 0xFFF) - 1  # the last halfword of the heap's first page
        add5 = 5 << 20 | R["a0"] << 15 | R["a0"] << 7 | 0x13  # addi a0, a0, 5, across the page boundary
        a.li("a0", 10)
        a.li("t0", p)
        for off, half in ((0, add5 & 0xFFFF), (2, add5 >> 16), (4, 0x8082)):  # then c.jr ra
            a.li("t1", half)
            a.sh("t1", off, "t0")
        a.jalr("ra", "t0", 0)
        a.li("t0", heap_start)
        a.li("t1", 0x8082_458D)  # c.li a1, 3; c.jr ra
        a.sw("t1", 0, "t0")
        a.jalr("ra", "t0", 0)
        finish(a, L)
    g["heap-code"] = make(heap_code)

    def io_code(a, L):
        a.li("t0", L["input"])
        a.jalr("ra", "t0", 0)
        finish(a, L)
    code = struct.pack("<II", 9 << 20 | R["a0"] << 7 | 0x13, 0x8067)  # addi a0, x0, 9; jalr x0, 0(ra)
    g["io-code"] = make(io_code, mc=dev_mc, fixture={"input.bin": code})

    def advice_tape(a, L):
        a.advice(8, "s0")
        a.advice(4, "s1")
        a.advice(2, "s2")
        a.advice(1, "s3")
        a.la("a1", "data")
        a.li("a0", ADVICE_WRITE)
        a.li("a2", 8)
        a.host_io()
        a.advice(8, "s4")
        finish(a, L)
    g["advice-tape"] = make(advice_tape, fixture={"advice_tape.bin": PREFILLED_TAPE}, data=bytes(range(0x10, 0x18)))

    def pass1(a, L):
        a.la("a1", "data")
        a.li("a0", ADVICE_WRITE)
        a.li("a2", len(PASS_ADVICE))
        a.host_io()
        finish(a, L)

    def pass2(a, L):
        a.la("t0", "data")
        for i in range(len(PASS_ADVICE) // 8):
            a.advice(8, "s0")
            a.ld("s1", 8 * i, "t0")
            a.assert_eq("s0", "s1", 0)
        finish(a, L)
    g["advice-pass1"] = make(pass1, data=PASS_ADVICE)
    g["advice-pass2"] = make(pass2, data=PASS_ADVICE, fixture={"advice_tape.bin": PASS_ADVICE})

    def zero_pad(a, L):
        a.addi("s0", "zero", 3)
        finish(a, L)
        a.w(0)
        a.i(0x180, 0, 2, R["s0"], 0x73)  # csrrs s0, satp, x0: decode_elf takes it, it never runs
    g["ok-zero-pad"] = make(zero_pad)

    def jump(target):
        def gen(a, L):
            a.li("t0", target(L))
            a.jalr("zero", "t0", 0)
            finish(a, L)
        return make(gen)
    g["f-fetch-heap-end"] = jump(lambda L: L["heap_end"])
    g["f-fetch-past-ram"] = jump(lambda L: L["heap_end"] - 2)
    g["f-fetch-io-overflow"] = jump(lambda L: L["io_end"] + 8)
    g["f-fetch-peripheral"] = jump(lambda L: 0x1020)
    g["f-fetch-zero"] = jump(lambda L: 8)

    def r_literal(a, L):
        finish(a, L)
        a.i(CSR["mstatus"], 0, 3, R["s0"], 0x73)  # csrrc after the halt, never executed
    g["r-literal"] = make(r_literal)

    def r_odd(a, L):
        finish(a, L)
        a.byte(0)
    g["r-odd-text"] = make(r_odd, pad=False)

    def r_trunc(a, L):
        finish(a, L)
        a.h(0x0013)  # the low half of a 4-byte instruction ends the text
    g["r-trunc-word"] = make(r_trunc, pad=False)
    return g


def main():
    out = pathlib.Path(sys.argv[1])
    g = {}
    dev_mc = dict(MC, max_input_size=16, max_output_size=32, max_trusted_advice_size=16, max_untrusted_advice_size=32)
    dev_fix = {"input.bin": bytes(range(1, 17)), "trusted_advice.bin": bytes([0xA0 + k for k in range(16)]),
               "untrusted_advice.bin": bytes([0xC0 + k for k in range(20)])}
    g["lrsc"] = make(lrsc)
    g["device"] = make(device, mc=dev_mc, fixture=dev_fix)
    g["advice"] = make(advice_guest, mc=dev_mc, fixture=dev_fix, data=ADV_BUF)

    def fault(body, mc=MC, fixture=None):
        def gen(a, L):
            a.li("a0", a8(L["stack_end"] + 128) + 64)
            body(a, L)
            finish(a, L)
        return make(gen, mc=mc, fixture=fixture)
    g["f-lh-odd"] = fault(lambda a, L: a.lh("s0", 1, "a0"))
    g["f-lw-2mod4"] = fault(lambda a, L: a.lw("s0", 2, "a0"))
    g["f-sw-2mod4"] = fault(lambda a, L: a.sw("s0", 6, "a0"))
    g["f-ld-4mod8"] = fault(lambda a, L: a.ld("s0", 4, "a0"))
    g["f-sd-4mod8"] = fault(lambda a, L: a.sd("s0", 4, "a0"))
    g["f-lrw-2mod4"] = fault(lambda a, L: (a.addi("a0", "a0", 2), a.lr(False, "s0", "a0")))
    g["f-lrd-4mod8"] = fault(lambda a, L: (a.addi("a0", "a0", 4), a.lr(True, "s0", "a0")))
    g["f-scw-below-ram"] = fault(lambda a, L: (a.li("a0", L["output"]), a.sc(False, "s0", "a0", "t0")))
    g["f-lrw-below-ram"] = fault(lambda a, L: (a.li("a0", L["output"]), a.lr(False, "s0", "a0")))
    # A failing SC still stores (the old value): into the stack canary, the tracer panics.
    g["f-sc-fail-canary"] = fault(lambda a, L: (a.li("a0", L["stack_end"] + 8), a.sc(False, "s0", "a0", "t0")))
    g["f-sb-canary"] = fault(lambda a, L: (a.li("a0", L["stack_end"] + 127), a.sb("t0", 0, "a0")))
    g["f-ld-heap-end"] = fault(lambda a, L: (a.li("a0", L["heap_end"]), a.ld("s0", 0, "a0")))
    g["f-ld-io-end"] = fault(lambda a, L: (a.li("a0", L["io_end"]), a.ld("s0", 0, "a0")))
    g["f-sd-input"] = fault(lambda a, L: (a.li("a0", L["input"]), a.sd("t0", 0, "a0")))
    g["f-ld-peripheral"] = fault(lambda a, L: (a.li("a0", 0x1000_0000), a.ld("s0", 0, "a0")))
    g["f-advice-underflow"] = fault(lambda a, L: a.advice(1, "s0"))
    g["f-assert-eq-0"] = fault(lambda a, L: (a.li("t0", 1), a.assert_eq("t0", "zero", 0)))
    g["f-csrrc"] = fault(lambda a, L: a.i(CSR["mstatus"], 0, 3, R["s0"], 0x73))
    g["f-csr-satp"] = fault(lambda a, L: a.i(0x180, 0, 2, R["s0"], 0x73))
    g["f-inline-unregistered"] = fault(lambda a, L: a.r(0x40, R["a0"], R["a0"], 0, 0, 0x0B))

    # x-: the review findings m1, m4 and n1, where Magnetar diverged before the fix round (comments as written then).
    # x-heap-end-unaligned: .bss ends at 4 mod 8, so program_size and heap_end are 4 mod 8. The doubleword at
    # heap_end - 4 starts below heap_end, so Jolt accesses it (its RAM has ceil(size / 8) words); Magnetar's RAM
    # has floor((heap_end - RAM) / 8) words.
    def heap_tail(a, L):
        a.li("a0", L["heap_end"] - 4)
        a.li("t0", 0x1234)
        a.sw("t0", 0, "a0")
        a.lw("s0", 0, "a0")
        finish(a, L)
    g["x-heap-end-unaligned"] = make(heap_tail, data=bytes(8), bss=12, pad=False)

    # x-store-text-dword: .data starts at text_end, which is 4 mod 8, so its first word shares a doubleword with
    # the last instruction. Jolt rewrites that doubleword (same code bytes, decode cache invalidated); Magnetar
    # refuses any store whose doubleword overlaps the code image.
    def text_dword(a, L):
        a.la("a0", "data")
        a.li("t0", 0x55)
        a.sw("t0", 0, "a0")
        a.lw("s0", 0, "a0")
        finish(a, L)
        if a.size() % 8 == 0:
            a.addi("zero", "zero", 0)
    g["x-store-text-dword"] = make(text_dword, data=bytes(8), data_gap=0, pad=False)

    # x-advice-io-end: a VirtualHostIO advice write of the one byte at io_end. Jolt's host-read check passes
    # (address_fault tests `ea > io_end`, and the byte's doubleword is device-readable), so the tape gets one 0
    # byte and AdviceLB reads it. Magnetar's advice_write rejects the range (a load at or above io_end), so
    # AdviceLB underflows the tape.
    def adv_io_end(a, L):
        a.li("a0", ADVICE_WRITE)
        a.li("a1", L["io_end"])
        a.li("a2", 1)
        a.host_io()
        a.advice(1, "s0")
        finish(a, L)
    g["x-advice-io-end"] = make(adv_io_end)

    g.update(fix_guests(dev_mc))

    for name, (elf_bytes, psize, mc, fixture, asm) in g.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "program.elf").write_bytes(elf_bytes)
        (d / "program.json").write_text(json.dumps({"mem_conf": mc}, indent=1) + "\n")
        if fixture:
            (d / "fixture").mkdir(exist_ok=True)
            for k, v in fixture.items():
                (d / "fixture" / k).write_bytes(v)
        L = layout(mc, psize)
        print(f"{name}: {asm.size()} code bytes, program_size {psize:#x}, stack_end {L['stack_end']:#x}, "
              f"heap_end {L['heap_end']:#x}, io_end {L['io_end']:#x}")


if __name__ == "__main__":
    main()
