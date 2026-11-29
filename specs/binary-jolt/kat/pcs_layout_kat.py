#!/usr/bin/env python3
"""Known-answer values for the Jolt-mode PCS layout geometry digest (specs/binary-jolt/jolt/J10-slots.md J10.3).

geometry = digest_framed(b"magnetar/jolt/pcs-layout", parts), digest_framed as in statement_kat.py (SHA3-256 over
u64_le(len x) || x for x in [tag] ++ parts), with one framed part per field:
  [backend byte (1)] ++ [slot count k, u64 LE (8)] ++ per slot, in layout order:
  [slot id (1)], [role (1)], [lifetime (1)], [log_carriers after J10.5's raise, u64 LE (8)], [row geometry digest (32)]
so 2 + 5k parts. Codes: backend 0 Akita, 1 WHIR, 2 flock; role 0 Trace, 1 UntrustedAdvice, 2 TrustedAdvice,
3 Program, 0x80 | i Precompile(i); lifetime 0 Preprocessed, 1 Trusted, 2 Proof (crates/binary-jolt pcs/mod.rs
role_code and lifetime_code). The row geometry digests below are placeholders (0x33.., 0x44.., 0x55..),
as J4.3's KAT uses a placeholder identity: the KAT pins the framing, not a backend's row digest.
Run: python3 -I specs/binary-jolt/kat/pcs_layout_kat.py  (prints pcs_layout_kat.json's content).
"""
import hashlib
import json
import struct

ROLE = dict(Trace=0, UntrustedAdvice=1, TrustedAdvice=2, Program=3)
LIFETIME = dict(Preprocessed=0, Trusted=1, Proof=2)


def digest_framed(tag, parts):
    h = hashlib.sha3_256()
    for x in [tag] + parts:
        h.update(struct.pack('<Q', len(x)))
        h.update(x)
    return h.digest()


def layout_parts(backend, slots):
    parts = [bytes([backend]), struct.pack('<Q', len(slots))]
    for slot_id, role, lifetime, log_carriers, row_digest in slots:
        parts += [bytes([slot_id]), bytes([ROLE[role]]), bytes([LIFETIME[lifetime]]), struct.pack('<Q', log_carriers),
                  row_digest]
    return parts


def case(label, backend, slots):
    parts = layout_parts(backend, slots)
    return {
        'case': label,
        'parts_hex': [p.hex() for p in parts],
        'geometry': digest_framed(b'magnetar/jolt/pcs-layout', parts).hex(),
    }


def main():
    trace = (0, 'Trace', 'Proof', 25, bytes([0x33]) * 32)
    one = case('one slot: Akita (0), the trace (id 0, Trace, Proof, 2^25 carriers, row digest 0x33*32)', 0, [trace])
    three = case('three slots: WHIR (1), program (id 2, Program, Preprocessed, 2^22, 0x44*32), trusted advice '
                 '(id 1, TrustedAdvice, Trusted, 2^15, 0x55*32), trace (id 0, Trace, Proof, 2^25, 0x33*32)', 1,
                 [(2, 'Program', 'Preprocessed', 22, bytes([0x44]) * 32),
                  (1, 'TrustedAdvice', 'Trusted', 15, bytes([0x55]) * 32), trace])
    # WHIR's real rows at rate 1/4 (`Geometry::identity().geometry` of the program 2^22, trusted advice 2^15 and trace
    # 2^25 rows, from crates/binary-jolt `identity_is_j10_3s_layout_geometry`): the identity of that layout under WHIR.
    whir_rows = [bytes.fromhex(h) for h in (
        '50a465989aa22d16a07767182717c256c7af28483b140612bccb4f28eac096a3',
        'de2f99782ec78f2b63c70ea5c12d4150fd694c3184c85dd71ea9626282c8ec7f',
        '1f984afe6f9243c553f70d5f370983333e39ecfe1711239bf2fa40cbcc61e19f')]
    whir = case('three slots: WHIR (1) at rate 1/4 with its real rows: program (id 2, Program, Preprocessed, 2^22), '
                'trusted advice (id 1, TrustedAdvice, Trusted, 2^15), trace (id 0, Trace, Proof, 2^25)', 1,
                [(2, 'Program', 'Preprocessed', 22, whir_rows[0]), (1, 'TrustedAdvice', 'Trusted', 15, whir_rows[1]),
                 (0, 'Trace', 'Proof', 25, whir_rows[2])])
    print(json.dumps([one, three, whir], indent=1))


if __name__ == '__main__':
    main()
