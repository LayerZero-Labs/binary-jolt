#!/usr/bin/env python3
"""J3-C: inline sites and the code-table rows their sequences need (per-site instantiation, J11.2).

For each ELF, over the merged text ranges of Jolt's admission image (`decode_elf`: the executable sections at or above
RAM_START, sorted, with overlapping or adjacent ranges merged, bytes in section-header order; the runtime image has the
same bytes, J5.3):
- `decode_elf`'s linear sweep of each merged range (RVC aware, a halfword whose low two bits are not 0b11 is a
  16-bit instruction, zero halfwords are padding) gives the instruction starts, also across section seams;
- **every** even PC p with p + 4 inside the range is examined, starts and interior halfwords alike. If the halfword
  at p has low bits 0b11 and the 32-bit word at p has major opcode 0x0B or 0x2B, it is an inline word;
- an inline word at a PC that is not an instruction start gets a non-live row (J5.6 N9, J11.1): no sequence rows.
  Those words are counted as "interior";
- an inline word of an unregistered key gets a non-live row (J11.1);
- rule S2 (J11.2): a site at an instruction start with rs3 = x0, of a kind whose template reads x12 (`reads_rs3` in
  `data/translate.json`), gets a non-live row (J5.6 N8);
- every other inline word is a live site. Its sequence rows are the kind's binary-jolt rows - 1 (`magnetar_rows` in
  `data/translate.json`);
- the text size is counted in halfwords (one guest row per halfword, J9).
A's template rows (J8) are not included; the table builder adds them.

No third-party dependencies. Usage: sites.py [--json OUT] ELF [ELF ...] | sites.py --self-test   (python3 -I)
"""
import hashlib
import json
import os
import struct
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def sections(data):
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a little-endian ELF64")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    out = []
    for i in range(shnum):
        name, typ, flags, addr, off, size = struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize)
        out.append(dict(name=name, type=typ, flags=flags, addr=addr, off=off, size=size))
    strtab = out[shstrndx]
    for s in out:
        raw = data[strtab["off"] + s["name"]:]
        s["name"] = raw[:raw.index(0)].decode()
    return out


def load_kinds():
    rows = {}
    for k in json.load(open(os.path.join(HERE, "data", "translate.json")))["inlines"]:
        rows[(k["opcode"], k["funct3"], k["funct7"])] = (k["name"], k["magnetar_rows"], k["reads_rs3"])
    return rows


RAM_START = 0x8000_0000


def images(data):
    """Jolt's admission image (`jolt:crates/jolt-program/src/image/elf.rs` `decode_elf`): the bytes of every section at
    or above RAM_START, in section-header order (a later section overwrites an earlier one where they overlap), and the
    text ranges (SHT_PROGBITS with SHF_EXECINSTR) sorted and merged where they overlap or touch (`merge_ranges`). The
    runtime image of `setup_program` loads the same sections in the same order (J5.3), so it has the same bytes."""
    memory, text = {}, []
    for s in sections(data):
        if s["addr"] < RAM_START:
            continue
        if s["type"] != 8:  # SHT_NOBITS has no file bytes
            for k, b in enumerate(data[s["off"]:s["off"] + s["size"]]):
                memory[s["addr"] + k] = b
        if s["type"] == 1 and s["flags"] & 0x4:
            text.append((s["addr"], s["addr"] + s["size"]))
    text.sort()
    merged = []
    for a, b in text:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return memory, [tuple(r) for r in merged]


def scan_bytes(data, kinds):
    memory, ranges = images(data)
    text_halfwords = 0
    sites, interior, s2, unregistered = Counter(), Counter(), Counter(), Counter()
    seq_rows = 0
    seq_rows_without_n9 = 0
    for lo, hi in ranges:
        body = bytes(memory.get(a, 0) for a in range(lo, hi))
        text_halfwords += len(body) // 2
        # decode_elf's sweep over the merged range: the N9 instruction starts.
        starts = set()
        i = 0
        while i + 1 < len(body):
            h, = struct.unpack_from("<H", body, i)
            if h & 3 == 3:
                starts.add(i)
                i += 4
            else:
                if h:
                    starts.add(i)
                i += 2
        # Every even PC of the range: inline candidates of the runtime image.
        for i in range(0, len(body) - 3, 2):
            h, = struct.unpack_from("<H", body, i)
            if h & 3 != 3:
                continue
            w, = struct.unpack_from("<I", body, i)
            if w & 0x7F not in (0x0B, 0x2B):
                continue
            key = (w & 0x7F, (w >> 12) & 7, w >> 25)
            if key not in kinds:
                unregistered[f"{key[0]:#04x}/{key[1]}/{key[2]}"] += 1
                continue
            name, rows, reads_rs3 = kinds[key]
            s2_hit = (w >> 7) & 31 == 0 and reads_rs3
            if not s2_hit:
                seq_rows_without_n9 += rows - 1
            if i not in starts:
                interior[name] += 1  # N9: non-live
                continue
            if s2_hit:
                s2[name] += 1  # N8: non-live
                continue
            sites[name] += 1
            seq_rows += rows - 1
    return dict(
        text_ranges=[[hex(a), hex(b)] for a, b in ranges],
        text_halfwords=text_halfwords,
        sites=dict(sorted(sites.items())),
        sites_total=sum(sites.values()),
        interior_nonlive_n9=dict(sorted(interior.items())),
        s2_nonlive_n8=dict(sorted(s2.items())),
        unregistered_nonlive=dict(sorted(unregistered.items())),
        sequence_rows=seq_rows,
        table_rows=text_halfwords + seq_rows,
        table_rows_without_n9=text_halfwords + seq_rows_without_n9,
    )


def scan(path, kinds):
    data = open(path, "rb").read()
    r = scan_bytes(data, kinds)
    return dict(elf=os.path.relpath(path, os.path.dirname(os.path.dirname(path))), sha256=hashlib.sha256(data).hexdigest(), **r)


def elf64(sections_spec):
    """A minimal ELF64 (little-endian) with the given sections [(name, sh_type, sh_flags, addr, bytes)] and a
    .shstrtab, for the self-test."""
    names = b"\0" + b"".join(n.encode() + b"\0" for n, *_ in sections_spec) + b".shstrtab\0"
    body = bytearray(64)
    offs = []
    for _, _, _, _, payload in sections_spec:
        offs.append(len(body))
        body += payload
    str_off = len(body)
    body += names
    while len(body) % 8:
        body.append(0)
    shoff = len(body)
    shdrs = [bytes(64)]
    pos = 1
    for (n, typ, flags, addr, payload), off in zip(sections_spec, offs):
        shdrs.append(struct.pack("<IIQQQQIIQQ", pos, typ, flags, addr, off, len(payload), 0, 0, 2, 0))
        pos += len(n) + 1
    shdrs.append(struct.pack("<IIQQQQIIQQ", pos, 3, 0, 0, str_off, len(names), 0, 0, 1, 0))
    body += b"".join(shdrs)
    hdr = bytearray(b"\x7fELF\x02\x01\x01" + bytes(9))
    hdr += struct.pack("<HHIQQQIHHHHHH", 2, 0xF3, 1, RAM_START, 0, shoff, 0, 64, 0, 0, 64, len(shdrs), len(shdrs) - 1)
    body[:64] = hdr
    return bytes(body)


def self_test():
    """A 32-bit inline word split across two adjacent executable sections is one instruction start of the merged
    sweep (a live site), as `decode_elf` sweeps merged ranges (round-3 #2); an inline word formed inside a 32-bit
    instruction is an interior word (N9); a per-section sweep would see neither correctly."""
    sha = 0x0000_000B | (12 << 7) | (10 << 15) | (11 << 20)  # SHA256_INLINE (f3 0, f7 0), rs3 x12
    kinds = {(0x0B, 0, 0): ("SHA256_INLINE", 1864, False)}
    exe = 0x2 | 0x4
    # Section A: c.nop, then the low half of `sha`; section B (adjacent): its high half, then c.nop c.nop.
    a = struct.pack("<HH", 0x0001, sha & 0xFFFF)
    b = struct.pack("<HHH", sha >> 16, 0x0001, 0x0001)
    r = scan_bytes(elf64([(".text.a", 1, exe, RAM_START, a), (".text.b", 1, exe, RAM_START + 4, b)]), kinds)
    assert r["text_ranges"] == [[hex(RAM_START), hex(RAM_START + 10)]], r
    assert r["sites"] == {"SHA256_INLINE": 1} and not r["interior_nonlive_n9"], r
    # An ADDI whose upper halfword is 0x000B, then the high half of `sha`: the word at +2 is an interior inline word.
    addi = 0x0000_0013 | (0x000B << 16)
    c = struct.pack("<IH", addi, sha >> 16) + struct.pack("<H", 0x0001)
    r = scan_bytes(elf64([(".text", 1, exe, RAM_START, c)]), kinds)
    assert r["sites_total"] == 0 and r["interior_nonlive_n9"] == {"SHA256_INLINE": 1}, r
    print("sites.py self-test: OK (split instruction across adjacent sections; interior inline word)")


def main(argv):
    if argv[:1] == ["--self-test"]:
        self_test()
        return
    out = None
    if argv[:1] == ["--json"]:
        out, argv = argv[1], argv[2:]
    kinds = load_kinds()
    results = [scan(p, kinds) for p in argv]
    for r in results:
        total = r["table_rows"]
        print(f"{r['elf']}: text {r['text_halfwords']:,} halfwords; {r['sites_total']} live sites, "
              f"non-live: interior (N9) {sum(r['interior_nonlive_n9'].values())}, "
              f"rs3 = x0 (N8) {sum(r['s2_nonlive_n8'].values())}, unregistered keys {sum(r['unregistered_nonlive'].values())}; "
              f"sequence rows {r['sequence_rows']:,}, table rows {total:,} "
              f"(2^{(total - 1).bit_length() - 1} < rows <= 2^{(total - 1).bit_length()}); "
              f"without N9 the table would have {r['table_rows_without_n9']:,} rows")
    if out:
        json.dump(dict(schema="j3-inline-sites/v1", elfs=results), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
