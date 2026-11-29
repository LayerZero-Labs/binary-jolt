#!/bin/bash
# Build jolt-rows against a read-only Jolt checkout at 44a878f0.
# usage: build.sh <jolt-checkout> <cargo-target-dir>
set -euo pipefail
JOLT_DIR=$1; TARGET=$2
HERE=$(cd "$(dirname "$0")" && pwd)
test "$(git -C "$JOLT_DIR" rev-parse HEAD)" = 44a878f0748ccb176064312794d95440f525a180
ln -sfn "$JOLT_DIR" "$HERE/../jolt"
cd "$HERE"
CARGO_TARGET_DIR=$TARGET cargo build --release 2>&1 | tail -5
ls -la "$TARGET/release/jolt-rows"
