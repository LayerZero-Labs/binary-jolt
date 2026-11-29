#!/usr/bin/env python3
"""Known-answer values for the Jolt-mode kind-1 statement encoding (specs/binary-jolt/jolt.md J4.3).

Independent of the Rust code: digest_framed(tag, parts) = SHA3-256 over (u64_le(len x) || x) for x in [tag] ++ parts,
which is `crates/binary-jolt/src/statement.rs` `digest_framed` with jolt-transcript's default digest hash (SHA3-256).
Run: python3 -I specs/binary-jolt/kat/statement_kat.py  (prints statement_kat.json's content).
"""
import hashlib
import json
import struct


def digest_framed(tag, parts):
    h = hashlib.sha3_256()
    for x in [tag] + parts:
        h.update(struct.pack('<Q', len(x)))
        h.update(x)
    return h.digest()


def main():
    backend, ct_encoding = bytes([0]), bytes.fromhex('aabbccdd')
    ct_digest = digest_framed(b'magnetar/jolt/trusted-advice', [backend, ct_encoding])
    identity, program_key = bytes([0x11]) * 32, bytes([0x22]) * 32
    inputs, outputs = bytes([1, 2, 3]), bytes([7, 0, 0]).rstrip(b'\x00')
    with_ct = digest_framed(b'magnetar/jolt/statement',
                            [identity, program_key, inputs, outputs, bytes([0]), bytes([1]), ct_digest, bytes([3])])
    without_ct = digest_framed(b'magnetar/jolt/statement',
                               [identity, program_key, inputs, outputs, bytes([1]), bytes([0]), b'', bytes([0xFF])])
    print(json.dumps({
        'ct_digest(backend 0, encoding aabbccdd)': ct_digest.hex(),
        'statement(identity 0x11*32, key 0x22*32, inputs 010203, outputs 07, p 0, flag 1, ct_digest, d_U 3)': with_ct.hex(),
        'statement(same, p 1, flag 0, empty part, d_U 0xFF)': without_ct.hex(),
    }, indent=1))


if __name__ == '__main__':
    main()
