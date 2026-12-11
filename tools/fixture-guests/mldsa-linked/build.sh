#!/bin/bash
# Builds the linked ML-DSA guest (specs/nullstar/mldsa.md V12) for N records with Jolt's CLI at the execution pin
# 708e6a05 and records it as a corpus entry in tests/fixtures/jolt-guests' layout.
# usage: [PARAM=44|87] mldsa-linked/build.sh <build-dir> [N]     (N a power of two in 1..=8192, default 4) writes
#   <build-dir>/out/<entry>/{program.elf, program.json, fixture/{input.bin, trusted_advice.bin,
#   untrusted_advice.bin, expected.json}}, <entry> = mldsa-linked-<N> (ML-DSA-44, the default) or mldsa87-linked-<N>.
# It clones Jolt (JOLT_REPO, default https://github.com/a16z/jolt) at 708e6a05 into <build-dir>/jolt (Jolt's
# toolchain, Rust 1.99.1, with the riscv64imac target and rust-src) and builds its CLI; runs ../mldsa/gen (the same
# deterministic cases as the mldsa-batch / mldsa87-batch guests, with ml-dsa's native verdicts) into
# <build-dir>/gen-<N> (gen87-<N>);
# instantiates the workspace <build-dir>/ws (Cargo.toml.in, guest/ with lib.rs.in sized for N, runner/) and runs the
# runner, which compiles the guest through the SDK, lays the cases out as V12 records and verdict words, traces the
# guest with them as advice, checks its output and writes the entry.
# Sizes: max_trusted_advice_size = the next power of two of R N plus the message area (R = 4096 for ML-DSA-44, 8192 for ML-DSA-87: the set's record size,
# specs/nullstar/mldsa.md V12.1, V13, V15), max_untrusted_advice_size = 8 N (at least 8), input 8, output 64.
# Environment: MSG_BYTES (average message length, default 512), STACK_SIZE (8192), HEAP_SIZE (4096), MAX_TRACE_LENGTH (4194304), CARGO_BUILD_JOBS (4).
# Install: rsync -a <build-dir>/out/mldsa-linked-<N>/ tests/fixtures/mldsa-linked-guests/mldsa-linked-<N>/
#          rsync -a <build-dir>/out/mldsa87-linked-<N>/ tests/fixtures/mldsa87-linked-guests/mldsa87-linked-<N>/
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n '4,6p' "$0" >&2; exit 2; }
B=$(mkdir -p "$1" && cd "$1" && pwd); HERE=$(cd "$(dirname "$0")" && pwd)
N=${2:-4}
[ "$N" -ge 1 ] && [ "$N" -le 8192 ] && [ $(( N & (N - 1) )) -eq 0 ] || { echo "N must be a power of two in 1..=8192"; exit 2; }
PIN=708e6a0519e372065b0f504e31c85fb7fe5b5bba
JOLT_REPO=${JOLT_REPO:-https://github.com/a16z/jolt.git}
STACK_SIZE=${STACK_SIZE:-8192}; HEAP_SIZE=${HEAP_SIZE:-4096}; MAX_TRACE_LENGTH=${MAX_TRACE_LENGTH:-4194304}
MSG_BYTES=${MSG_BYTES:-512}
# MSG_IN_LANE=512: the fixed-length message variant (specs/nullstar/mldsa.md V17): 512-byte messages in the records,
# checked by the lane; entries <prefix>-m<MSG_IN_LANE>-<N>.
MSG_IN_LANE=${MSG_IN_LANE:-0}
# MSG_FIXED=1: every guest-hashed message exactly MSG_BYTES long (the default variant with fixed-length messages).
MSG_FIXED=${MSG_FIXED:-0}
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4}
PARAM=${PARAM:-44}
case "$PARAM" in
  44) RECORD=4096; PK_BYTES=1312; SIG_BYTES=2420; GEN_FEATURES=; PREFIX=mldsa-linked; GEN_OUT=gen ;;
  87) RECORD=8192; PK_BYTES=2592; SIG_BYTES=4627; GEN_FEATURES="--features p87"; PREFIX=mldsa87-linked; GEN_OUT=gen87 ;;
  *) echo "PARAM must be 44 or 87"; exit 2 ;;
esac
# The variant's records are 8192 bytes for both sets (params44m.rs / params87m.rs, STMT_LOG = 16).
[ "$MSG_IN_LANE" -gt 0 ] && { PREFIX=$PREFIX-m$MSG_IN_LANE; GEN_OUT=$GEN_OUT-m$MSG_IN_LANE; RECORD=8192; }
MAX_UNTRUSTED=$(( 8 * N ))   # N is a power of two, so 8 N is one too, and at least 8
MAX_INPUT=8; MAX_OUTPUT=64

[ -d "$B/jolt/.git" ] || git clone -q "$JOLT_REPO" "$B/jolt"
git -C "$B/jolt" checkout -q "$PIN"
[ -z "$(git -C "$B/jolt" status --porcelain)" ] || { echo "$B/jolt has local changes"; exit 1; }
TC=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$B/jolt/rust-toolchain.toml"); export RUSTUP_TOOLCHAIN=$TC
rustup toolchain install "$TC" --profile minimal > /dev/null 2>&1 || true
rustup target add riscv64imac-unknown-none-elf > /dev/null; rustup component add rust-src > /dev/null
(cd "$B/jolt" && CARGO_TARGET_DIR="$B/cli" cargo build --release --locked --bin jolt 2>&1 | tail -1)
export JOLT_PATH=$B/cli/release/jolt

# The cases (../mldsa/gen, its own workspace and lock).
G=$B/$GEN_OUT-$N
(cd "$HERE/../mldsa/gen" && CARGO_TARGET_DIR="$B/gen-target" cargo run --release --locked -q $GEN_FEATURES -- "$G" "$N" "$( [ "$MSG_IN_LANE" -gt 0 ] && echo "=$MSG_IN_LANE" || { [ "$MSG_FIXED" = 1 ] && echo "=$MSG_BYTES" || echo "$MSG_BYTES"; } )")
# Trusted advice: the N records, then the message area (per message 4 length and 6 zero bytes and the message, padded to 8),
# rounded up to a power of two (Jolt's advice sizes).
MAX_TRUSTED=$(MSG_IN_LANE=$MSG_IN_LANE python3 -c '
import struct, sys
d = open(sys.argv[1], "rb").read(); n = struct.unpack("<I", d[:4])[0]; o = 4; area = 0
for _ in range(n):
    l = struct.unpack("<I", d[o:o + 4])[0]; o += 4 + l; area += (10 + l + 7) // 8 * 8
import os
t = int(sys.argv[2]) * n + (0 if int(os.environ["MSG_IN_LANE"]) else area)
print(1 << (t - 1).bit_length())' "$G/messages.bin" "$RECORD")

# The workspace: guest and runner. Without a committed Cargo.lock, resolution starts from ../mldsa's.
W=$B/ws
rm -rf "$W"; mkdir -p "$W/guest/src" "$W/runner/src"
sed "s#@JOLT@#$B/jolt#g" "$HERE/Cargo.toml.in" > "$W/Cargo.toml"
sed "s#@JOLT@#$B/jolt#g" "$HERE/guest/Cargo.toml.in" > "$W/guest/Cargo.toml"
sed "s#@JOLT@#$B/jolt#g" "$HERE/runner/Cargo.toml.in" > "$W/runner/Cargo.toml"
sed -e "s#@N@#$N#" -e "s#@MAX_TRUSTED@#$MAX_TRUSTED#g" -e "s#@MAX_UNTRUSTED@#$MAX_UNTRUSTED#g" \
  -e "s#@MAX_INPUT@#$MAX_INPUT#g" -e "s#@MAX_OUTPUT@#$MAX_OUTPUT#g" -e "s#@STACK_SIZE@#$STACK_SIZE#" \
  -e "s#@HEAP_SIZE@#$HEAP_SIZE#" -e "s#@MAX_TRACE_LENGTH@#$MAX_TRACE_LENGTH#" \
  -e "s#@RECORD@#$RECORD#" -e "s#@PK_BYTES@#$PK_BYTES#" -e "s#@SIG_BYTES@#$SIG_BYTES#" -e "s#@PARAM@#$PARAM#" -e "s#@MSG_IN_LANE@#$MSG_IN_LANE#" \
  "$HERE/guest/src/lib.rs.in" > "$W/guest/src/lib.rs"
cp "$HERE/guest/src/main.rs" "$W/guest/src/main.rs"
cp "$HERE/runner/src/main.rs" "$W/runner/src/main.rs"
LOCKED=--locked
if [ -f "$HERE/Cargo.lock" ]; then cp "$HERE/Cargo.lock" "$W/Cargo.lock"; else LOCKED=; cp "$HERE/../mldsa/Cargo.lock" "$W/Cargo.lock"; fi
# UPDATE_LOCK=1: resolve from the committed lock without --locked (after a dependency change) and write it back.
[ "${UPDATE_LOCK:-0}" = 1 ] && LOCKED=
(cd "$W" && CARGO_TARGET_DIR="$B/target" cargo build --release $LOCKED -p mldsa-linked-runner > "$B/build-runner.log" 2>&1) \
  || { echo "runner build failed:"; grep -A12 "^error" "$B/build-runner.log" | head -40; exit 1; }
[ -f "$HERE/Cargo.lock" ] || echo "no committed Cargo.lock: the resolved one is $W/Cargo.lock"
[ "${UPDATE_LOCK:-0}" = 1 ] && cp "$W/Cargo.lock" "$HERE/Cargo.lock" && echo "updated $HERE/Cargo.lock"

# The SDK builds the guest under $TMPDIR/jolt-guest-targets, from inside the workspace (jolt build -p).
mkdir -p "$B/tmp" "$B/out"; export TMPDIR=$B/tmp
E=$B/out/$PREFIX-$N
rm -rf "$E"
(cd "$W" && "$B/target/release/mldsa-linked-runner" "$G" "$E")
echo "$PREFIX-$N: $(wc -c < "$E/program.elf") bytes ELF, $(wc -c < "$E/fixture/trusted_advice.bin") bytes trusted advice -> $E"
