#!/bin/bash
# Layered layout of crates/binary-jolt/src (docs/cleanup/orchestration.md, "Crate layout"). macOS sed (`sed -i ''`).
#
# Phase A (default) moves the files and keeps every old path compiling through root re-exports, so it can run on a
# merged tree without touching any other file's `use` lines. Phase B (`--rewrite`) rewrites `crate::<old>` and
# `binary_jolt::<old>` paths to the new ones and drops the re-exports. Run on a clean tree, after the per-area cleanup
# branches are merged.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)/crates/binary-jolt/src"

MOVES="simd:field eq:field
sumcheck:subprotocols spartan:subprotocols twist:subprotocols tree:subprotocols router:subprotocols dl:subprotocols
next:subprotocols mosaic:subprotocols mtable:subprotocols bitz:subprotocols fpcheck:subprotocols
exec:zkvm rom:zkvm inlines:zkvm jolt_eei:zkvm witness:zkvm columns:zkvm circuit:zkvm statement:zkvm
statement_jolt:zkvm prover:zkvm
pool:runtime workers:runtime timing:runtime measure:runtime"

doc() {
  case $1 in
    field) echo "GF(2^128) kernels (SIMD, x86 PCLMUL) and eq tables." ;;
    subprotocols) echo "The binary-field reductions: sumcheck, Spartan, Twist, trees, Routers, DL, Next, Mosaic, M table, BitZ, fpcheck." ;;
    zkvm) echo "Jolt guest execution, the bit-sliced witness, the circuits, the statement and the Jolt prover." ;;
    runtime) echo "Prover runtime: the table pool, the rayon pools, timing and measurement." ;;
  esac
}
members() { for mv in $MOVES; do [[ ${mv#*:} == "$1" ]] && echo "${mv%%:*}"; done | sort; }

if [[ "${1:-}" == "--rewrite" ]]; then
  for mv in $MOVES; do
    m=${mv%%:*} l=${mv#*:}
    for f in $(grep -rlE "(crate|binary_jolt)::$m\b" . ../tests ../benches 2>/dev/null || true); do
      sed -i '' -E "s/(crate|binary_jolt)::$m([^a-z_0-9])/\1::$l::$m\2/g" "$f"
    done
  done
  sed -i '' '/^\/\/ Old paths (layout phase A)/,$d' lib.rs
  echo "phase B done: cargo check --all-targets; fix grouped imports (use crate::{a, b}) by hand"
  exit 0
fi

mkdir -p field subprotocols zkvm runtime
for mv in $MOVES; do
  m=${mv%%:*} l=${mv#*:}
  if [[ -f $m.rs ]]; then git mv "$m.rs" "$l/$m.rs"; fi
  if [[ -d $m ]]; then git mv "$m" "$l/$m"; fi
done
git mv simd_x86.rs field/simd_x86.rs   # simd.rs's #[path = "simd_x86.rs"] resolves beside it
# The PCS's generated pins and Akita catalog live under pcs/.
git mv pcs_pins.rs pcs/pins.rs
git mv akita_catalog pcs/akita_catalog
sed -i '' 's|include!("../pcs_pins.rs")|include!("pins.rs")|; s|#\[path = "../akita_catalog/|#[path = "akita_catalog/|' pcs/akita.rs
sed -i '' 's|src/pcs_pins.rs|src/pcs/pins.rs|g' ../tools/gen_pcs_pins.py
# Files one directory deeper: one more `../` in their include paths.
for f in zkvm/circuit.rs zkvm/circuit/jolt.rs zkvm/prover/templates/inlines/data.rs; do
  sed -i '' -E 's/(include_(str|bytes)!\(")\.\.\//\1..\/..\//g' "$f"
done

# `pub(in path)` needs the module's real path (a re-export does not do).
for mv in $MOVES; do
  m=${mv%%:*} l=${mv#*:}
  for f in $(grep -rl "pub(in crate::$m" . || true); do
    sed -i '' -E "s/pub\(in crate::$m([^a-z_0-9])/pub(in crate::$l::$m\1/g" "$f"
  done
done

for l in field subprotocols zkvm runtime; do
  { echo "//! $(doc $l)"; echo; for m in $(members $l); do echo "pub mod $m;"; done; } > "$l/mod.rs"
done

{
  echo "//! Magnetar's bit-sliced RISC-V execution witness, binary-field proof reductions and commitment backends."
  echo "pub mod field;"
  echo "pub mod pcs;"
  echo "pub mod protocol;"
  echo "pub mod runtime;"
  echo "pub mod subprotocols;"
  echo "pub mod zkvm;"
  echo
  echo "// Old paths (layout phase A): removed by \`orchestration-layout.sh --rewrite\`."
  for l in field subprotocols zkvm runtime; do
    echo "pub use $l::{$(members $l | paste -sd, - | sed 's/,/, /g')};"
  done
} > lib.rs
echo "phase A done: cargo check --all-targets; python3 .github/scripts/doc_guardrails.py (fix moved-file links)"
