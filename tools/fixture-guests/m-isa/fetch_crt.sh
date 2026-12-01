#!/bin/bash
# Fetches the compiler-rt builtins the m-isa build uses (llvm-project llvmorg-21.1.8, compiler-rt/lib/builtins;
# Apache-2.0 WITH LLVM-exception) into <dir> and checks each file against compiler-rt.sha256.
# usage: m-isa/fetch_crt.sh <dir>
set -euo pipefail
DIR=$1; HERE=$(cd "$(dirname "$0")" && pwd)
URL=https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-21.1.8/compiler-rt/lib/builtins
SUM=$(command -v sha256sum || echo "shasum -a 256")
while read -r sha path; do
  mkdir -p "$DIR/$(dirname "$path")"
  [ -f "$DIR/$path" ] || curl -sSfL -o "$DIR/$path" "$URL/$path"
  [ "$($SUM "$DIR/$path" | cut -d' ' -f1)" = "$sha" ] || { echo "$path: sha256 mismatch"; exit 1; }
done < "$HERE/compiler-rt.sha256"
echo "compiler-rt builtins: $(wc -l < "$HERE/compiler-rt.sha256") files in $DIR"
