#!/bin/bash
# Export the pinned guests to an external directory.
# Usage: dump.sh <jolt-checkout> <build-dir> <out-dir> [entry filter]
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "usage: $0 <jolt-checkout> <build-dir> <out-dir> [entry filter]" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd) || exit 1
exec "$here/generate.sh" export "$2" "$3" "${4:-}" "$1"
