#!/bin/bash
# Builds the ML-DSA-44 (or, with PARAM=87, ML-DSA-87) batch-verification guest for N signatures with Jolt's CLI at
# the execution pin 708e6a05 and records it as a corpus entry in tests/fixtures/jolt-guests' layout.
# usage: [PARAM=44|87] mldsa/build.sh <build-dir> [N]     (N in 1..=256, default 4) writes <build-dir>/out/<entry>/
#   {program.elf, program.json, fixture/{input.bin, trusted_advice.bin, untrusted_advice.bin, expected.json}}
#   with <entry> = mldsa-batch-<N> for ML-DSA-44 (the default) and mldsa87-batch-<N> for ML-DSA-87.
# It clones https://github.com/a16z/jolt at 708e6a05 into <build-dir>/jolt (Jolt's toolchain, Rust 1.99.1, with the
# riscv64imac target and rust-src) and builds its CLI; runs gen/ (the deterministic batch: N key pairs, messages,
# external-mu cases, some invalid on purpose) into <build-dir>/gen-<N> (gen87-<N>); instantiates the workspace
# <build-dir>/ws (Cargo.toml.in, guest/ with lib.rs.in sized for N and PARAM, runner/; this directory's Cargo.lock)
# and runs the runner, which compiles the guest through the SDK, as Jolt's hosts do:
#   jolt build -p mldsa-batch-guest --backtrace off --stack-size <S> --heap-size <H> -- --release --features guest
# then traces it with Jolt's tracer, checks the public output against the generator's expected results and writes the
# entry. Environment: PARAM (44), STACK_SIZE (default 131072 for 44, 262144 for 87), HEAP_SIZE (32768),
# MAX_TRACE_LENGTH (268435456; 2147483648 for ML-DSA-87 N = 32). ml-dsa keeps every intermediate on the stack:
# ML-DSA-87 needs about 235 KiB (128, 160 and 192 KiB overflow in the tracer).
# Install: rsync -a <build-dir>/out/mldsa-batch-<N>/ tests/fixtures/mldsa-guests/mldsa-batch-<N>/
#          rsync -a <build-dir>/out/mldsa87-batch-<N>/ tests/fixtures/mldsa87-guests/mldsa87-batch-<N>/
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n '4,6p' "$0" >&2; exit 2; }
B=$(mkdir -p "$1" && cd "$1" && pwd); HERE=$(cd "$(dirname "$0")" && pwd)
N=${2:-4}
[ "$N" -ge 1 ] && [ "$N" -le 256 ] || { echo "N must be in 1..=256"; exit 2; }
PIN=708e6a0519e372065b0f504e31c85fb7fe5b5bba
# The parameter set: the ml-dsa type, the record sizes (pk || mu || sig), the generator feature and the entry prefix.
PARAM=${PARAM:-44}
case "$PARAM" in
  44) MLDSA=MlDsa44; SCHEME=ML-DSA-44; PK_BYTES=1312; SIG_BYTES=2420; GEN_FEATURES=; PREFIX=mldsa; GEN_OUT=gen
      DEFAULT_STACK=131072 ;;
  87) MLDSA=MlDsa87; SCHEME=ML-DSA-87; PK_BYTES=2592; SIG_BYTES=4627; GEN_FEATURES="--features p87"; PREFIX=mldsa87
      GEN_OUT=gen87; DEFAULT_STACK=262144 ;;
  *) echo "PARAM must be 44 or 87"; exit 2 ;;
esac
RECORD_BYTES=$(( PK_BYTES + 64 + SIG_BYTES ))
STACK_SIZE=${STACK_SIZE:-$DEFAULT_STACK}; HEAP_SIZE=${HEAP_SIZE:-32768}; MAX_TRACE_LENGTH=${MAX_TRACE_LENGTH:-268435456}
# The postcard-serialized batch: a varint length (at most 3 bytes for N <= 256) and 4 + N * RECORD_BYTES bytes (3796
# for ML-DSA-44, 7283 for ML-DSA-87), rounded up to a multiple of 4096.
MAX_INPUT_SIZE=$(( (4 + N * RECORD_BYTES + 3 + 4095) / 4096 * 4096 ))

[ -d "$B/jolt/.git" ] || git clone -q https://github.com/a16z/jolt.git "$B/jolt"
git -C "$B/jolt" checkout -q "$PIN"
[ -z "$(git -C "$B/jolt" status --porcelain)" ] || { echo "$B/jolt has local changes"; exit 1; }
TC=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$B/jolt/rust-toolchain.toml"); export RUSTUP_TOOLCHAIN=$TC
rustup toolchain install "$TC" --profile minimal > /dev/null 2>&1 || true
rustup target add riscv64imac-unknown-none-elf > /dev/null; rustup component add rust-src > /dev/null
(cd "$B/jolt" && CARGO_TARGET_DIR="$B/cli" cargo build --release --locked --bin jolt 2>&1 | tail -1)
export JOLT_PATH=$B/cli/release/jolt

# The batch (the generator's own workspace and lock).
G=$B/$GEN_OUT-$N
(cd "$HERE/gen" && CARGO_TARGET_DIR="$B/gen-target" cargo run --release --locked -q $GEN_FEATURES -- "$G" "$N")

# The workspace: guest and runner. Without a committed Cargo.lock, resolution starts from Jolt's.
W=$B/ws
rm -rf "$W"; mkdir -p "$W/guest/src" "$W/runner/src"
sed "s#@JOLT@#$B/jolt#g" "$HERE/Cargo.toml.in" > "$W/Cargo.toml"
sed "s#@JOLT@#$B/jolt#g" "$HERE/guest/Cargo.toml.in" > "$W/guest/Cargo.toml"
sed "s#@JOLT@#$B/jolt#g" "$HERE/runner/Cargo.toml.in" > "$W/runner/Cargo.toml"
sed -e "s#@STACK_SIZE@#$STACK_SIZE#" -e "s#@HEAP_SIZE@#$HEAP_SIZE#" -e "s#@MAX_INPUT_SIZE@#$MAX_INPUT_SIZE#" \
  -e "s#@MAX_TRACE_LENGTH@#$MAX_TRACE_LENGTH#" -e "s#@MLDSA@#$MLDSA#g" -e "s#@SCHEME@#$SCHEME#" \
  -e "s#@PK_BYTES@#$PK_BYTES#" -e "s#@SIG_BYTES@#$SIG_BYTES#" "$HERE/guest/src/lib.rs.in" > "$W/guest/src/lib.rs"
cp "$HERE/guest/src/main.rs" "$W/guest/src/main.rs"
cp "$HERE/runner/src/main.rs" "$W/runner/src/main.rs"
LOCKED=--locked
if [ -f "$HERE/Cargo.lock" ]; then cp "$HERE/Cargo.lock" "$W/Cargo.lock"; else LOCKED=; cp "$B/jolt/Cargo.lock" "$W/Cargo.lock"; fi
(cd "$W" && CARGO_TARGET_DIR="$B/target" cargo build --release $LOCKED -p mldsa-batch-runner > "$B/build-runner.log" 2>&1) \
  || { echo "runner build failed:"; grep -A12 "^error" "$B/build-runner.log" | head -40; exit 1; }
[ -f "$HERE/Cargo.lock" ] || echo "no committed Cargo.lock: the resolved one is $W/Cargo.lock"

# The SDK builds the guest under $TMPDIR/jolt-guest-targets, from inside the workspace (jolt build -p).
mkdir -p "$B/tmp" "$B/out"; export TMPDIR=$B/tmp
E=$B/out/$PREFIX-batch-$N
rm -rf "$E"
(cd "$W" && "$B/target/release/mldsa-batch-runner" "$G" "$E")
echo "$PREFIX-batch-$N: $(wc -c < "$E/program.elf") bytes ELF, $(wc -c < "$E/fixture/input.bin") bytes input -> $E"
