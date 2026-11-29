#!/bin/bash
# J4h: builds Jolt's CLI and the example dumper against a read-only Jolt checkout at 44a878f0 and records Jolt's
# examples as corpus entries (dumper/src/main.rs). Run under the build lock (it compiles the guests).
# usage: dump.sh <jolt-checkout> <build-dir> <out-dir> [entry filter]
#   <build-dir> must lie outside any directory whose .cargo/config.toml replaces the arkworks git source (the
#   dumper and the guests resolve Jolt's own dependencies); CARGO_TARGET_DIR defaults to <build-dir>/target.
set -uo pipefail
JOLT=$(cd "$1" && pwd); B=$2; OUT=$3; FILTER=${4:-}
HERE=$(cd "$(dirname "$0")" && pwd)
test "$(git -C "$JOLT" rev-parse HEAD)" = 44a878f0748ccb176064312794d95440f525a180
mkdir -p "$B" "$OUT"
T=${CARGO_TARGET_DIR:-$B/target}
rsync -a --delete --exclude target "$HERE/dumper/" "$B/dumper/"
ln -sfn "$JOLT" "$B/jolt"
[ -f "$B/dumper/Cargo.lock" ] || cp "$JOLT/Cargo.lock" "$B/dumper/Cargo.lock"   # Jolt's versions as the start
TC=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$JOLT/rust-toolchain.toml")
rustup target add --toolchain "$TC" riscv64imac-unknown-none-elf > /dev/null
rustup component add --toolchain "$TC" rust-src > /dev/null   # the Jolt CLI builds the guests with -Zbuild-std
(cd "$JOLT" && CARGO_TARGET_DIR=$T cargo build --release --locked --bin jolt 2>&1 | tail -2)
# One dumper build per feature set (SETS, default "std nostd field c"; dumper/Cargo.toml), each run from inside Jolt's
# workspace (the guests are its members and build with the Jolt CLI, as Jolt's hosts do). std guests need ZeroOS's
# musl toolchain, which the CLI installs under $HOME/.zeroos (point HOME at a user-local directory); `c` needs
# CC_riscv64imac_unknown_none_elf (a RISC-V C compiler).
RC=0
for S in ${SETS:-std nostd field c}; do
  echo "== set $S"
  if [ -z "${CC_riscv64imac_unknown_none_elf:-}" ]; then
    # The RISC-V gcc of ZeroOS's musl toolchain (the std set's CLI run installs it) compiles the guests' C code
    # (malloc's shim, secp256k1-sys in recover-ecdsa).
    G=$(ls $HOME/.zeroos/musl/bin/riscv64*-gcc 2>/dev/null | head -1)
    [ -n "$G" ] && export CC_riscv64imac_unknown_none_elf=$G AR_riscv64imac_unknown_none_elf=${G%gcc}ar && echo "CC $G"
  fi
  (cd "$B/dumper" && CARGO_TARGET_DIR=$T/$S cargo build --release --no-default-features --features $S > $B/build-$S.log 2>&1) \
    || { echo "dumper build ($S) failed:"; grep -A12 "^error" $B/build-$S.log | head -60; RC=1; continue; }
  (cd "$JOLT" && JOLT_PATH=$T/release/jolt "$T/$S/release/j4h-dumper" "$OUT" $FILTER) || RC=1
done
git -C "$JOLT" diff --quiet || { echo "the Jolt checkout changed"; git -C "$JOLT" status --short | head; exit 1; }
exit $RC
