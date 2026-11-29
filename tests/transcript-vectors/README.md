# Full-prefix transcript vectors

`frozen-reference.json` is an exact copy of a frozen transcript reference-vector
file kept outside this repository (SHA-256
`7c039bc0bff21274e491ea776d0a0aa7b116067b17718d66e6a13ca920661611`).
It preserves both original input/output pairs, including the zero-work
continuation and the selected fixture nonce 74. The reference script that
produced it (also not part of this repository) has SHA-256
`095ae2e25aa7ca3b9cded1c9e861d4eed9bbe15c3f9580b8f4e4fbe97c40bb85`.

Run `python3 tests/transcript-vectors/check_full_prefix.py` to
independently verify the vendored digest and all SHAKE bytes with Python
`hashlib` and `struct`. The thirteen additional FS cases cover partial/full rate
blocks, empty/nonempty tapes, several work widths and all encoded integer
fields. `--write` regenerates the Rust constants consumed by the autodiscovered
`jolt-transcript/tests/full_prefix.rs` integration test.

Nine additional framed-prefix oracles cover namespace separation, reusable
full-context caches, reads at multiple lengths and single-byte context
mutations, including a 162,821-byte opaque engineering context. Setup callers
can use `FramedPrefix`, `PrefixLimits` and `RawTape` without a proof root, gate
or nonce. The FS constructor still uses namespace zero and its unchanged
bootstrap grammar. Generic namespace support does not admit extra selected
oracle roles: actual callers enforce the registered namespace inventory.

These small payloads are engineering fixtures, not selected public headers,
commitments, role catalogs or production admission. Nonzero arbitrary copy/role
values test generic byte binding; the callers must enforce the selected roster.
The backend checks contiguous prover/nonce sequences, fixed record shapes,
the separate gate, work nonce policy and caller-supplied caps. Complete
application/PCS grammar and end-of-proof exhaustion remain downstream.
