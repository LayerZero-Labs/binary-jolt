#!/usr/bin/env bash
# Round trip of this directory against upstream Plonky3 @ 0d803737 (README.md, "Round trip").
#
# usage: bash roundtrip.sh PLONKY3_CLONE
#
# PLONKY3_CLONE is a git clone of Plonky3 that has the commit; it is only read. The round trip runs in two temporary
# worktrees at the commit, of a private repository that borrows the clone's objects, all removed at the end (also when
# INT or TERM stops it):
#   1. `local.diff` is applied and `git diff` must give it back hunk for hunk. Its bytes are bound into the WHIR
#      backend's protocol identity, so it is checked, never rewritten; its `index` lines and the function names after
#      its hunk headers are not compared.
#   2. This directory's crate files (each crate's `src/`, `build.rs` and `README.md`, the files vendor.py copies),
#      without their notice lines, replace upstream's, and `local-prover.diff` is written again: `git diff` from
#      upstream with `local.diff` to them, in one fixed format, files upstream's .gitignore names and deleted files
#      included. Binary files are refused: the patches carry text only.
#   3. In a fresh worktree, upstream with `local.diff` and the new `local-prover.diff` applied, run through vendor.py,
#      must give this directory's crates back byte for byte, and the notice lines must be on exactly the source files
#      the two diffs change.
# A notice line is the first line of a changed source file, and the only one in it: "Modified" on a file upstream has,
# "Added" on a new one. A directory in sync is a fixed point: the run leaves `git status` clean.
set -euo pipefail
export LC_ALL=C
REV=0d803737b681774186cd283b1fd2d8e493655c82
NM='// Modified by LayerZero Labs in 2026 (from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.'
NA='// Added by LayerZero Labs in 2026 (not from Plonky3); see third-party/plonky3-0d803737/MODIFICATIONS.md.'
V=$(cd "$(dirname "$0")" && pwd)
U=$(cd "${1:?usage: bash roundtrip.sh PLONKY3_CLONE}" && pwd)
T=$(mktemp -d)
G=$T/repo
W=$T/upstream
R=$T/rebuilt
# git with no line-ending conversion from the user's or the system's configuration or attributes files, so that the
# worktrees hold upstream's bytes, as vendor.py copies them. The private repository keeps out the clone's own
# configuration and info/attributes, and has no template, so no info/attributes of its own.
ugit() { GIT_ATTR_NOSYSTEM=1 git -c core.autocrlf=false -c core.eol=lf -c core.attributesFile=/dev/null "$@"; }
cleanup() { rm -rf "$T"; }
# Bash 3.2 runs no EXIT trap when a signal ends the script, so INT and TERM clean up themselves.
trap cleanup EXIT
trap 'cleanup; trap - EXIT; exit 130' INT
trap 'cleanup; trap - EXIT; exit 143' TERM
fail() { echo "roundtrip: $*" >&2; exit 1; }
# gdiff DIR ARGS...: `git diff` in DIR in the patch format, independent of the user's git configuration.
gdiff() {
  ugit -C "$1" -c core.quotepath=false -c diff.suppressBlankEmpty=false diff --no-color --no-ext-diff --no-textconv \
    --no-renames --no-relative --diff-algorithm=myers --indent-heuristic --unified=3 --inter-hunk-context=0 \
    --src-prefix=a/ --dst-prefix=b/ -O/dev/null "${@:2}"
}
# Drops the `index` lines and the function names after the hunk headers.
canon() { sed -E -e '/^index [0-9a-f]+\.\.[0-9a-f]+( [0-7]+)?$/d' -e 's/^(@@ -[0-9]+(,[0-9]+)? \+[0-9]+(,[0-9]+)? @@).*/\1/'; }

# The private repository, on the clone's objects (and its shallow boundary, for a shallow clone).
common=$(cd "$U" && cd "$(git rev-parse --git-common-dir)" && pwd)
ugit init -q --template= "$G"
mkdir -p "$G/.git/objects/info"
echo "$common/objects" > "$G/.git/objects/info/alternates"
if [ -f "$common/shallow" ]; then cp "$common/shallow" "$G/.git/shallow"; fi

# 1. local.diff
ugit -C "$G" worktree add -q --detach "$W" $REV
ugit -C "$W" apply --index "$V/local.diff"
gdiff "$W" --cached | canon > "$T/local.diff"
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
: > "$T/notice-M"
: > "$T/notice-A"
while IFS= read -r -d '' f; do
  rel=${f#"$T/vendored/"}
  n=$(grep -cxF -e "$NM" -e "$NA" "$f" || true)
  if [ "$n" = 0 ]; then continue; fi
  [ "$n" = 1 ] || fail "$rel: $n notice lines (a changed source file has one, its first line)"
  first=$(head -n 1 "$f")
  if [ "$first" = "$NM" ]; then
    echo "$rel" >> "$T/notice-M"
  elif [ "$first" = "$NA" ]; then
    echo "$rel" >> "$T/notice-A"
  else
    fail "$rel: the notice line is not the file's first line"
  fi
  tail -n +2 "$f" > "$T/stripped"
  cat "$T/stripped" > "$f"
done < <(find "$T/vendored" -type f -name '*.rs' -print0)
sort -o "$T/notice-M" "$T/notice-M"
sort -o "$T/notice-A" "$T/notice-A"
for c in "${crates[@]}"; do
  rm -rf "${W:?}/$c/src"
  mkdir -p "$W/$c"
  cp -R "$T/vendored/$c/src" "$W/$c/src"
  for f in build.rs README.md; do
    rm -f "$W/$c/$f"
    if [ -e "$T/vendored/$c/$f" ]; then cp "$T/vendored/$c/$f" "$W/$c/$f"; fi
  done
done
# New files (ignored names too) are marked intent-to-add so the diff shows them; a deleted file stays an unstaged
# removal, which the diff keeps.
ugit -C "$W" add --intent-to-add --force --ignore-removal .
binary=$(gdiff "$W" --numstat | awk -F'\t' '$1 == "-" {print $3}')
[ -z "$binary" ] || fail "binary files, which the patches cannot carry: $binary"
gdiff "$W" | canon > "$T/local-prover.diff"
if cmp -s "$T/local-prover.diff" "$V/local-prover.diff"; then
  echo "roundtrip: local-prover.diff unchanged"
else
  cp "$T/local-prover.diff" "$V/local-prover.diff"
  echo "roundtrip: local-prover.diff rewritten (git diff shows the change)"
fi

# 3. Upstream with the two diffs, through vendor.py, gives the crates back; the notice lines mark the changed sources.
ugit -C "$G" worktree add -q --detach "$R" $REV
ugit -C "$R" apply --index "$V/local.diff"
ugit -C "$R" apply --index "$V/local-prover.diff"
gdiff "$R" --cached --name-status | awk -F'\t' '$1 == "M" && $2 ~ /\.rs$/ {print $2}' | sort > "$T/changed-M"
gdiff "$R" --cached --name-status | awk -F'\t' '$1 == "A" && $2 ~ /\.rs$/ {print $2}' | sort > "$T/changed-A"
diff -u "$T/changed-M" "$T/notice-M" || fail "the 'Modified' notice lines are not on exactly the changed upstream files"
diff -u "$T/changed-A" "$T/notice-A" || fail "the 'Added' notice lines are not on exactly the added files"
python3 -I "$V/vendor.py" "$R" "$T/out" > /dev/null
diff -r "$T/out" "$T/vendored" || fail "upstream with the two diffs, through vendor.py, does not give these crates back"
echo "roundtrip: local.diff reproduces; the two diffs rebuild the ${#crates[@]} crates through vendor.py; notice lines on $(cat "$T/notice-M" "$T/notice-A" | wc -l | tr -d ' ') files"
