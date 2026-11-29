#!/bin/sh
# Regenerates tests/fixtures/jolt-uncompress-rv64.bin: classic Jolt's RVC expansion of every
# 16-bit parcel, `uncompress_rv64_instruction(h)` for h = 0..65535 as u32 LE (0xffffffff: Jolt
# rejects the parcel), for the decode differential in tests/rv64imac.rs.
#
# usage: gen_jolt_rvc.sh JOLT_CHECKOUT WORK_DIR
# The Jolt checkout is only read: crates/jolt-riscv/src/uncompress.rs is copied into WORK_DIR and
# compiled there with rustc (nothing is built inside the checkout). Pinned input: Jolt 92688c2d4.
set -eu
JOLT=$1
WORK=$2
OUT=$(cd "$(dirname "$0")" && pwd)/jolt-uncompress-rv64.bin
mkdir -p "$WORK"
cp "$JOLT/crates/jolt-riscv/src/uncompress.rs" "$WORK/uncompress.rs"
cat > "$WORK/main.rs" <<'RS'
#[allow(dead_code)]
mod uncompress;
use std::io::Write;
fn main() {
    let mut out = Vec::with_capacity(4 << 16);
    for h in 0..=u16::MAX {
        out.extend_from_slice(&uncompress::uncompress_rv64_instruction(h).to_le_bytes());
    }
    std::io::stdout().write_all(&out).unwrap();
}
RS
rustc --edition 2021 -O "$WORK/main.rs" -o "$WORK/gen"
"$WORK/gen" > "$OUT"
echo "jolt: $(git -C "$JOLT" rev-parse HEAD) uncompress.rs sha256 $(shasum -a 256 "$WORK/uncompress.rs" | cut -d' ' -f1)"
echo "fixture: $(shasum -a 256 "$OUT")"
