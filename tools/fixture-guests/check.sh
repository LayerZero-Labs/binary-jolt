#!/bin/bash
# Rebuilds binary-jolt's own fixture guests from the sources in this directory and compares them with the committed
# files under tests/fixtures. See README.md for what each family needs and where it reproduces exactly.
# usage: tools/fixture-guests/check.sh <build-dir> [asm] [phase-a] [m-isa]      (default: all three)
#   asm      tests/fixtures/advice-guests (ELFs by elfs.sha256, program.json, fixture/) and
#            tests/fixtures/vr40-classes: Python 3 only; exact everywhere.
#   phase-a  the six ELFs of tests/fixtures/guests-phase-a: Jolt's CLI at 92688c2d (phase-a/build.sh). Exact on Linux
#            x86-64; on macOS every byte but the .comment section, whose linker string differs between the Linux and
#            macOS builds of Rust 1.95's rust-lld (same LLD commit).
#   m-isa    tests/fixtures/m-isa (14 ELFs, 14 ROMs) and the ROMs of tests/fixtures/guests-phase-a (the rv64im ROMs):
#            m-isa/build.py with clang 21.1.8 from LLVM's Linux x86-64 release. CLANG names it, or m-isa/fetch_llvm.sh
#            fetches it (2.0 GB) into <build-dir>/llvm; on other hosts the family is skipped.
set -uo pipefail
B=${1:?usage: check.sh <build-dir> [asm] [phase-a] [m-isa]}; shift
FAMILIES=${*:-asm phase-a m-isa}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(git -C "$HERE" rev-parse --show-toplevel); FIX=$REPO/tests/fixtures
mkdir -p "$B" && B=$(cd "$B" && pwd)
SUM=$(command -v sha256sum || echo "shasum -a 256")
RC=0
fail() { echo "  DIFF $*"; RC=1; }
same() { cmp -s "$1" "$2" || fail "$3"; }
objcopy_tool() {
  RUSTUP_TOOLCHAIN=1.95 rustup component add llvm-tools > /dev/null 2>&1
  local sysroot host; sysroot=$(RUSTUP_TOOLCHAIN=1.95 rustc --print sysroot)
  host=$(RUSTUP_TOOLCHAIN=1.95 rustc -vV | sed -n 's/^host: //p')
  echo "$sysroot/lib/rustlib/$host/bin/llvm-objcopy"
}

for F in $FAMILIES; do case $F in
asm)
  echo "== asm: advice guests and vr40-classes"
  rm -rf "$B/asm" && mkdir -p "$B/asm/advice" "$B/asm/fix"
  python3 -I "$HERE/asm/gen_advice_guests.py" "$B/asm/advice" > "$B/asm/advice.log" || { fail "advice generator failed"; continue; }
  python3 -I "$HERE/asm/gen_j2fix_elfs.py" "$B/asm/fix" > "$B/asm/fix.log" || { fail "vr40 generator failed"; continue; }
  while read -r sha path; do
    [ "$($SUM "$B/asm/advice/$path" | cut -d' ' -f1)" = "$sha" ] || fail "advice-guests/$path (elfs.sha256)"
  done < "$FIX/advice-guests/elfs.sha256"
  (cd "$FIX/advice-guests" && find . -type f \( -name program.json -o -path '*/fixture/*' \) | sort) | while read -r f; do
    cmp -s "$FIX/advice-guests/$f" "$B/asm/advice/$f" || echo "  DIFF advice-guests/$f"
  done | tee "$B/asm/diffs"; [ -s "$B/asm/diffs" ] && RC=1
  for f in program.elf program.json; do same "$FIX/vr40-classes/$f" "$B/asm/fix/vr40-classes/$f" "vr40-classes/$f"; done
  echo "  checked: 6 advice ELFs, their program.json and fixture files, vr40-classes" ;;
phase-a)
  echo "== phase-a: classic guests with Jolt's CLI at 92688c2d"
  "$HERE/phase-a/build.sh" "$B/phase-a" || { fail "phase-a build failed"; continue; }
  OC=$(objcopy_tool)
  for n in arithmetic branches memory ram-shifts ram-shifts-stack8192 software-sha256; do
    a=$FIX/guests-phase-a/$n.elf; b=$B/phase-a/out/$n.elf
    if cmp -s "$a" "$b"; then echo "  same $n.elf"; continue; fi
    "$OC" --remove-section=.comment "$a" "$B/phase-a/$n.committed.nc"; "$OC" --remove-section=.comment "$b" "$B/phase-a/$n.nc"
    if cmp -s "$B/phase-a/$n.committed.nc" "$B/phase-a/$n.nc"; then
      echo "  same $n.elf except .comment (this host's rust-lld identifies itself differently; exact on Linux x86-64)"
    else fail "guests-phase-a/$n.elf"; fi
  done ;;
m-isa)
  echo "== m-isa: C guests (clang bitcode, rust-lld LTO)"
  PINNED="clang version 21.1.8 (https://github.com/llvm/llvm-project 2078da43e25a4623cab2d0d60decddf709aaea28)"
  CL=${CLANG:-}
  if [ -z "$CL" ] || [ "$("$CL" --version 2>/dev/null | head -1)" != "$PINNED" ]; then
    if [ "$(uname -sm)" != "Linux x86_64" ]; then echo "  SKIPPED: needs LLVM's Linux x86-64 clang 21.1.8 (a Linux x86-64 host)"; continue; fi
    "$HERE/m-isa/fetch_llvm.sh" "$B/llvm" > /dev/null || { fail "clang fetch failed"; continue; }
    CL=$B/llvm/bin/clang
  fi
  [ "$("$CL" --version | head -1)" = "$PINNED" ] || { fail "unexpected clang: $("$CL" --version | head -1)"; continue; }
  "$HERE/m-isa/fetch_crt.sh" "$B/crt" || { fail "compiler-rt fetch failed"; continue; }
  rm -rf "$B/m-isa"
  CLANG=$CL CRT_BUILTINS=$B/crt python3 -I "$HERE/m-isa/build.py" "$B/m-isa" > "$B/m-isa.log" || { fail "m-isa build failed"; continue; }
  for isa in rv64i rv64im; do for f in "$FIX/m-isa/$isa"/*.elf "$FIX/m-isa/$isa"/*.rom; do
    same "$f" "$B/m-isa/$isa/$(basename "$f")" "m-isa/$isa/$(basename "$f")"; done; done
  for n in arithmetic branches memory software-sha256; do same "$FIX/guests-phase-a/$n.rom" "$B/m-isa/rv64im/$n.rom" "guests-phase-a/$n.rom"; done
  same "$FIX/guests-phase-a/ram-shifts-no-constant-pool.rom" "$B/m-isa/rv64im/ram-shifts.rom" "guests-phase-a/ram-shifts-no-constant-pool.rom"
  echo "  checked: 14 ELFs and 14 ROMs, and the 5 ROMs of guests-phase-a" ;;
*) echo "unknown family $F"; exit 2 ;;
esac; done
[ $RC = 0 ] && echo "check: OK" || echo "check: DIFFERENCES (above)"
exit $RC
