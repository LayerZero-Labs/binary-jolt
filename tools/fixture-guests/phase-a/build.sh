#!/bin/bash
# Builds the classic guests of tests/fixtures/guests-phase-a with Jolt's CLI at the fork base 92688c2d.
# usage: phase-a/build.sh <build-dir>   writes <build-dir>/out/<name>.elf
# It clones https://github.com/a16z/jolt at 92688c2d into <build-dir>/jolt (Jolt's toolchain, Rust 1.95, with the
# riscv64imac target and rust-src), builds the CLI, instantiates one guest crate per workload (Cargo.toml.in with the
# checkout's jolt-sdk, Jolt's Cargo.lock as the starting lock) and builds it as the original builds did:
#   jolt build -p t27-guest --backtrace off --stack-size <4096|8192> --heap-size 33554432 -- --release --features guest
set -euo pipefail
B=$(mkdir -p "$1" && cd "$1" && pwd); HERE=$(cd "$(dirname "$0")" && pwd)
PIN=92688c2d4618a84e2012cc72c1c46fc2bb1b587b
[ -d "$B/jolt/.git" ] || git clone -q https://github.com/a16z/jolt.git "$B/jolt"
git -C "$B/jolt" checkout -q "$PIN"
[ -z "$(git -C "$B/jolt" status --porcelain)" ] || { echo "$B/jolt has local changes"; exit 1; }
TC=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$B/jolt/rust-toolchain.toml"); export RUSTUP_TOOLCHAIN=$TC
rustup toolchain install "$TC" --profile minimal > /dev/null 2>&1 || true
rustup target add riscv64imac-unknown-none-elf > /dev/null; rustup component add rust-src > /dev/null
(cd "$B/jolt" && CARGO_TARGET_DIR="$B/cli" cargo build --release --locked --bin jolt 2>&1 | tail -1)
CLI=$B/cli/release/jolt
mkdir -p "$B/out"
crate() { # name source:destination...
  local g=$1; shift; rm -rf "$B/crates/$g"; mkdir -p "$B/crates/$g/src"
  sed "s#@JOLT_SDK@#$B/jolt/jolt-sdk#" "$HERE/Cargo.toml.in" > "$B/crates/$g/Cargo.toml"
  cp "$B/jolt/Cargo.lock" "$B/crates/$g/Cargo.lock"
  cp "$HERE/main.rs" "$B/crates/$g/src/main.rs"
  for f in "$@"; do cp "$HERE/${f%%:*}" "$B/crates/$g/src/${f#*:}"; done
  (cd "$B/crates/$g" && cargo metadata --format-version 1 --features guest > /dev/null)
}
build() { # crate stack name
  (cd "$B/crates/$1" && "$CLI" build -p t27-guest --backtrace off --stack-size "$2" --heap-size 33554432 -- \
    --release --features guest --locked --target-dir "$B/t/$3" > "$B/build-$3.log" 2>&1) \
    || { echo "$3: build failed"; tail -5 "$B/build-$3.log"; exit 1; }
  cp "$B/t/$3/riscv64imac-unknown-none-elf/release/t27-guest" "$B/out/$3.elf"
  echo "$3: $(wc -c < "$B/out/$3.elf") bytes"
}
for g in arithmetic branches memory; do crate $g $g.rs:lib.rs; build $g 4096 $g; done
crate ram-shifts ram-shifts/lib.rs:lib.rs ram-shifts/workloads.rs:workloads.rs; build ram-shifts 4096 ram-shifts; build ram-shifts 8192 ram-shifts-stack8192
crate software-sha256 software-sha256/lib.rs:lib.rs software-sha256/workloads.rs:workloads.rs; build software-sha256 4096 software-sha256
