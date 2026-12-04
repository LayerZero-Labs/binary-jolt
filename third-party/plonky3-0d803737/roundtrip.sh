#!/usr/bin/env bash
# Round trip of this directory against upstream Plonky3 @ 0d803737 (README.md, "Regenerate").
#
# usage: bash roundtrip.sh PLONKY3_CLONE
#
# PLONKY3_CLONE is a git clone of Plonky3 that has the commit. The round trip runs in a temporary worktree of it at
# the commit, removed at the end:
#   1. `local.diff` is applied and `git diff` must give it back hunk for hunk. Its bytes are bound into the WHIR
#      backend's protocol identity, so it is checked, never rewritten; its `index` lines and the function names after
#      its hunk headers are not compared.
#   2. This directory's crate sources, without their notice lines, replace upstream's, and `local-prover.diff` is
#      written again: `git diff` from upstream with `local.diff` to the vendored sources, in one fixed format.
#   3. vendor.py run on that worktree must give this directory's crates back: the same manifests and files, with a
#      notice line on exactly the source files the two diffs change ("Added" on new files, "Modified" on the others).
# A directory in sync is a fixed point: the run leaves `git status` clean.
set -euo pipefail
export LC_ALL=C
REV=0d803737b681774186cd283b1fd2d8e493655c82
NM='// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.'
NA='// Added by LayerZero Labs in 2026 (not from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.'
V=$(cd "$(dirname "$0")" && pwd)
U=$(cd "${1:?usage: bash roundtrip.sh PLONKY3_CLONE}" && pwd)
T=$(mktemp -d)
W=$T/upstream
cleanup() {
  git -C "$U" worktree remove --force "$W" 2> /dev/null || true
  rm -rf "$T"
}
trap cleanup EXIT
git -C "$U" worktree add -q --detach "$W" $REV
fail() { echo "roundtrip: $*" >&2; exit 1; }
# The patch format, independent of the user's git configuration.
gdiff() {
  git -C "$W" -c core.quotepath=false -c diff.suppressBlankEmpty=false diff --no-color --no-ext-diff --no-textconv \
    --no-renames --no-relative --diff-algorithm=myers --indent-heuristic --unified=3 --inter-hunk-context=0 \
    --src-prefix=a/ --dst-prefix=b/ -O/dev/null "$@"
}
# Drops the `index` lines and the function names after the hunk headers.
canon() { sed -E -e '/^index [0-9a-f]+\.\.[0-9a-f]+( [0-7]+)?$/d' -e 's/^(@@ -[0-9]+(,[0-9]+)? \+[0-9]+(,[0-9]+)? @@).*/\1/'; }

# 1. local.diff
git -C "$W" apply --index "$V/local.diff"
gdiff --cached | canon > "$T/local.diff"
canon < "$V/local.diff" | diff -u - "$T/local.diff" || fail "local.diff does not come back from upstream ($REV)"

# 2. local-prover.diff, from a copy of the crates without the notice lines.
mkdir "$T/vendored"
crates=()
for m in "$V"/*/Cargo.toml; do
  c=$(basename "$(dirname "$m")")
  crates+=("$c")
  cp -R "$V/$c" "$T/vendored/$c"
done
cp "$V"/LICENSE-* "$T/vendored/"
(cd "$T/vendored" && grep -rlxF --include='*.rs' -e "$NM" . | sed 's|^\./||' | sort) > "$T/notice-M" || true
(cd "$T/vendored" && grep -rlxF --include='*.rs' -e "$NA" . | sed 's|^\./||' | sort) > "$T/notice-A" || true
while read -r f; do
  grep -vxF -e "$NM" -e "$NA" "$T/vendored/$f" > "$T/stripped"
  cat "$T/stripped" > "$T/vendored/$f"
done < <(cat "$T/notice-M" "$T/notice-A")
for c in "${crates[@]}"; do
  rm -rf "${W:?}/$c/src"
  mkdir -p "$W/$c"
  cp -R "$T/vendored/$c/src" "$W/$c/src"
  for f in build.rs README.md; do
    if [ -e "$T/vendored/$c/$f" ]; then cp "$T/vendored/$c/$f" "$W/$c/$f"; fi
  done
done
git -C "$W" add --intent-to-add .
gdiff | canon > "$T/local-prover.diff"
if cmp -s "$T/local-prover.diff" "$V/local-prover.diff"; then
  echo "roundtrip: local-prover.diff unchanged"
else
  cp "$T/local-prover.diff" "$V/local-prover.diff"
  echo "roundtrip: local-prover.diff rewritten (git diff shows the change)"
fi

# 3. vendor.py gives the crates back, and the notice lines mark the changed sources.
gdiff HEAD --name-status | awk -F'\t' '$1 == "M" && $2 ~ /\.rs$/ {print $2}' | sort > "$T/changed-M"
gdiff HEAD --name-status | awk -F'\t' '$1 == "A" && $2 ~ /\.rs$/ {print $2}' | sort > "$T/changed-A"
diff -u "$T/changed-M" "$T/notice-M" || fail "the 'Modified' notice lines are not on exactly the changed upstream files"
diff -u "$T/changed-A" "$T/notice-A" || fail "the 'Added' notice lines are not on exactly the added files"
python3 -I "$V/vendor.py" "$W" "$T/out" > /dev/null
diff -r "$T/out" "$T/vendored" || fail "vendor.py does not give this directory's crates back"
echo "roundtrip: local.diff reproduces; vendor.py gives back the ${#crates[@]} crates; notice lines on $(cat "$T/notice-M" "$T/notice-A" | wc -l | tr -d ' ') files"
