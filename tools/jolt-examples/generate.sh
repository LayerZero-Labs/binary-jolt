#!/bin/bash
# Builds Jolt's examples from the third-party/jolt submodule (the Jolt pin) with Jolt's own CLI, records them as corpus
# entries (dumper/src/main.rs), and checks them against, or writes them to, tests/fixtures/jolt-guests.
#
# usage: tools/jolt-examples/generate.sh verify <build-dir> [entry filter]
#        tools/jolt-examples/generate.sh update <build-dir>
#        tools/jolt-examples/generate.sh export <build-dir> <out-dir> [entry filter] [Jolt checkout]
#   verify  build, then compare every file with tests/fixtures/jolt-guests/MANIFEST (exit 1 on any difference)
#   update  build, then replace tests/fixtures/jolt-guests with the outputs and rewrite its MANIFEST
#
# The Jolt pin is the submodule's commit as the superproject records it (its index: a staged pin move counts). Both
# verify and update require a clean checkout at that commit; verify also requires that MANIFEST names
# that commit. <build-dir> holds the dumper copy, the Cargo target directories, the guest builds and the outputs; it
# must lie outside any directory whose .cargo/config.toml replaces the arkworks git source (the dumper and the guests
# resolve Jolt's dependencies).
# Environment: CARGO_TARGET_DIR (default <build-dir>/target); JOLT_GUESTS_HOME, the home directory under which Jolt's
# CLI installs ZeroOS's musl toolchain (.zeroos; default $HOME); SETS (default "std nostd field c"; dumper/Cargo.toml).
# Building the `c` set needs a RISC-V C compiler: CC_riscv64imac_unknown_none_elf, else the gcc of ZeroOS's toolchain.
set -uo pipefail
usage() { sed -n '4,7p' "$0" >&2; exit 2; }
MODE=${1:-}; B=${2:-}
[ -n "$B" ] || usage
FILTER=
EXPORT=
EXTERNAL_JOLT=
DEFAULT_SETS="std nostd field c"
case "$MODE" in
  verify) [ "$#" -le 3 ] || usage; FILTER=${3:-} ;;
  update)
    [ "$#" -eq 2 ] || usage
    [ "${SETS:-$DEFAULT_SETS}" = "$DEFAULT_SETS" ] || { echo "update requires every guest set"; exit 2; }
    ;;
  export)
    [ "$#" -ge 3 ] && [ "$#" -le 5 ] && [ -n "$3" ] || usage
    EXPORT=$3; FILTER=${4:-}; EXTERNAL_JOLT=${5:-}
    ;;
  *) usage ;;
esac
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || exit 1
JOLT=$REPO/third-party/jolt
FIX=$REPO/tests/fixtures/jolt-guests

# Read the staged pin. A caller-supplied checkout is used in place and left untouched.
PIN=$(git -C "$REPO" ls-files -s third-party/jolt | awk '$1 == "160000" {print $2}')
[ -n "$PIN" ] || { echo "no third-party/jolt submodule in the index"; exit 1; }
if [ -n "$EXTERNAL_JOLT" ]; then
  JOLT=$(cd "$EXTERNAL_JOLT" && pwd) || exit 1
else
  git -C "$REPO" submodule update --init third-party/jolt || exit 1
fi
[ "$(git -C "$JOLT" rev-parse HEAD)" = "$PIN" ] || { echo "$JOLT is not at the pinned commit $PIN"; exit 1; }
[ -z "$(git -C "$JOLT" status --porcelain)" ] || { echo "$JOLT has local changes"; exit 1; }
if [ "$MODE" = verify ]; then
  M=$(sed -n 's/^# jolt-commit: //p' "$FIX/MANIFEST")
  [ "$M" = "$PIN" ] || { echo "MANIFEST names Jolt commit '$M', the submodule pins $PIN: run update"; exit 1; }
fi

mkdir -p "$B" || exit 1
B=$(cd "$B" && pwd -P) || exit 1
OUT=$B/out; T=${CARGO_TARGET_DIR:-$B/target}
if [ "$MODE" = export ]; then
  mkdir -p "$EXPORT" || exit 1
  EXPORT=$(cd "$EXPORT" && pwd -P) || exit 1
  case "$EXPORT/" in "$OUT/"*) echo "choose an export directory outside $OUT"; exit 2 ;; esac
fi
rm -rf "$OUT" && mkdir -p "$OUT" "$B/tmp" || exit 1
export TMPDIR=$B/tmp                     # the SDK builds each guest under $TMPDIR/jolt-guest-targets
export RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup} CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}
GHOME=${JOLT_GUESTS_HOME:-$HOME}
rsync -a --delete --exclude target "$HERE/dumper/" "$B/dumper/" || exit 1
ln -sfn "$JOLT" "$B/jolt"
TC=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$JOLT/rust-toolchain.toml")
export RUSTUP_TOOLCHAIN=$TC                # Jolt's toolchain for the CLI, the dumper and the guests, whatever the caller set
rustup toolchain install "$TC" --profile minimal > /dev/null 2>&1
rustup target add --toolchain "$TC" riscv64imac-unknown-none-elf > /dev/null || exit 1
rustup component add --toolchain "$TC" rust-src > /dev/null || exit 1   # the CLI builds the guests with -Zbuild-std
(cd "$JOLT" && CARGO_TARGET_DIR=$T cargo build --release --locked --bin jolt 2>&1 | tail -2) || exit 1
[ -x "$T/release/jolt" ] || { echo "the Jolt CLI did not build"; exit 1; }
# One dumper build per feature set, each run from inside Jolt's workspace (the guests are its members and build with
# the CLI, as Jolt's hosts do). std guests need ZeroOS's musl toolchain, which the CLI installs under
# $JOLT_GUESTS_HOME/.zeroos; its gcc then compiles the guests' C code (malloc's shim, secp256k1-sys in recover-ecdsa).
# The dumper's Cargo.lock is committed; without it (a new dumper), resolution starts from Jolt's versions.
LOCKED=--locked; [ -f "$B/dumper/Cargo.lock" ] || { LOCKED=; cp "$JOLT/Cargo.lock" "$B/dumper/Cargo.lock"; }
RC=0
for S in ${SETS:-$DEFAULT_SETS}; do
  echo "== set $S"
  if [ -z "${CC_riscv64imac_unknown_none_elf:-}" ]; then
    G=$(ls "$GHOME"/.zeroos/musl/bin/riscv64*-gcc 2>/dev/null | head -1)
    [ -n "$G" ] && export CC_riscv64imac_unknown_none_elf=$G AR_riscv64imac_unknown_none_elf=${G%gcc}ar && echo "CC $G"
  fi
  (cd "$B/dumper" && CARGO_TARGET_DIR=$T/$S cargo build --release $LOCKED --no-default-features --features $S \
    > "$B/build-$S.log" 2>&1) \
    || { echo "dumper build ($S) failed:"; grep -A12 "^error" "$B/build-$S.log" | head -60; RC=1; continue; }
  args=("$OUT")
  [ -z "$FILTER" ] || args+=("$FILTER")
  (cd "$JOLT" && HOME=$GHOME JOLT_PATH=$T/release/jolt "$T/$S/release/j4h-dumper" "${args[@]}") || RC=1
done
[ -z "$(git -C "$JOLT" status --porcelain)" ] || { echo "the build changed third-party/jolt:"; git -C "$JOLT" status --short | head; exit 1; }
[ $RC = 0 ] || { echo "some entries failed; nothing compared or written"; exit 1; }

if [ "$MODE" = export ]; then
  rsync -a "$OUT/" "$EXPORT/"
  exit $?
fi

# The outputs' digests, in MANIFEST's format (sha256sum's, paths relative to the corpus directory).
(cd "$OUT" && find . -type f | LC_ALL=C sort | sed 's#^\./##' | xargs sha256sum) > "$B/sums" || exit 1
if [ "$MODE" = verify ]; then
  if [ -n "$FILTER" ]; then
    # A filtered run checks only the entries it built.
    grep -v '^#' "$FIX/MANIFEST" | awk -v f="$FILTER" '{split($2, p, "/"); if (index(p[1], f)) print}' > "$B/expected"
  else
    grep -v '^#' "$FIX/MANIFEST" > "$B/expected"
  fi
  if diff -u "$B/expected" "$B/sums"; then
    echo "verify: $(wc -l < "$B/sums") files equal MANIFEST (Jolt $PIN)"
  else
    echo "verify: the build differs from MANIFEST (lines above: - MANIFEST, + this build)"; exit 1
  fi
  exit 0
fi

G=${CC_riscv64imac_unknown_none_elf:-}
mkdir -p "$FIX" && rsync -a --delete --exclude MANIFEST --exclude README.md "$OUT/" "$FIX/" || exit 1
{
  echo "# Jolt's examples, built by tools/jolt-examples/generate.sh from the third-party/jolt submodule."
  echo "# jolt-commit: $PIN"
  echo "# toolchain: $(rustc -V) (Jolt's rust-toolchain.toml), riscv64imac-unknown-none-elf, rust-src"
  echo "# zeroos: $(awk '/^name = "zeroos-build"/ {f = 1} f && /^source/ {print $3; exit}' "$JOLT/Cargo.lock" | tr -d '"')"
  echo "# c-compiler: ${G:+$("$G" --version | head -1)}"
  echo "# command: tools/jolt-examples/generate.sh update <build-dir>"
  cat "$B/sums"
} > "$FIX/MANIFEST"
echo "update: $(wc -l < "$B/sums") files written to tests/fixtures/jolt-guests (Jolt $PIN)"
