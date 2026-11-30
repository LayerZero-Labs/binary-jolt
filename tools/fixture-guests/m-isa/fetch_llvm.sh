#!/bin/bash
# Fetches clang 21.1.8 from LLVM's official Linux x86-64 release (llvmorg-21.1.8, LLVM-21.1.8-Linux-X64.tar.xz,
# 2.0 GB, checked by SHA-256) and extracts clang and its resource headers into <dir>: <dir>/bin/clang.
# usage: m-isa/fetch_llvm.sh <dir>
set -euo pipefail
DIR=$(mkdir -p "$1" && cd "$1" && pwd)
F=LLVM-21.1.8-Linux-X64.tar.xz; SHA=b3b7f2801d15d50736acea3c73982994d025b01c2f035b91ae3b49d1b575732b
P=LLVM-21.1.8-Linux-X64
[ "$(uname -sm)" = "Linux x86_64" ] || { echo "the pinned clang is LLVM's Linux x86-64 release"; exit 1; }
[ -x "$DIR/bin/clang" ] && exit 0
[ -f "$DIR/$F" ] || curl -sSfL -o "$DIR/$F" "https://github.com/llvm/llvm-project/releases/download/llvmorg-21.1.8/$F"
echo "$SHA  $DIR/$F" | sha256sum -c - > /dev/null
tar -xJf "$DIR/$F" -C "$DIR" --strip-components=1 --wildcards "$P/bin/clang" "$P/bin/clang-21" "$P/lib/clang/21/include/*"
rm -f "$DIR/$F"
"$DIR/bin/clang" --version | head -1
