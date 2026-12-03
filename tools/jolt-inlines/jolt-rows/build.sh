#!/bin/bash
# Build jolt-rows against a read-only Jolt checkout at 708e6a05.
# usage: build.sh <jolt-checkout> <cargo-target-dir>
set -euo pipefail
# One absolute path for both the commit check and the symlink Cargo resolves (a relative one resolves from the
# link's directory there).
JOLT_DIR=$(cd "$1" && pwd); TARGET=$2
HERE=$(cd "$(dirname "$0")" && pwd)
test "$(git -C "$JOLT_DIR" rev-parse HEAD)" = 708e6a0519e372065b0f504e31c85fb7fe5b5bba
git -C "$JOLT_DIR" diff --quiet HEAD || { echo "the Jolt checkout has local changes"; exit 1; }
ln -sfn "$JOLT_DIR" "$HERE/../jolt"
cd "$HERE"
CARGO_TARGET_DIR=$TARGET cargo build --release --locked 2>&1 | tail -5
ls -la "$TARGET/release/jolt-rows"
