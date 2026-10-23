#!/usr/bin/env bash
# Milestone snapshot: archive run data + tag the code, so a milestone exists in
# two independent places before it counts as done.
#
#   ./scripts/snapshot.sh m1-substrates "splits frozen and audited"
#
# Archives land OUTSIDE the repo (../_snapshots) so a repo mishap cannot take
# the data with it. The parent directory is Drive-synced, giving an off-machine
# copy automatically -- verify sync completed before deleting anything.

set -euo pipefail

TAG="${1:?usage: snapshot.sh <tag> [message]}"
MSG="${2:-milestone $TAG}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SNAP_DIR="$REPO_DIR/../_snapshots"
STAMP="$(date +%Y%m%d-%H%M%S)"
ARCHIVE="$SNAP_DIR/${TAG}_${STAMP}.tar.gz"

mkdir -p "$SNAP_DIR"
cd "$REPO_DIR"

echo "==> verifying before snapshot"
# The repo's own interpreter, not a bare python3: on this machine a bare
# python3 resolves to an Anaconda build with none of these dependencies, so the
# verification would fail for the wrong reason -- or, worse, pass in an
# environment that is not the one the run used.
PY_BIN="$REPO_DIR/.venv/bin/python"
[ -x "$PY_BIN" ] || PY_BIN="python3"
if ! "$PY_BIN" scripts/verify.py design >/dev/null; then
  echo "!! design verification FAILED -- refusing to snapshot a broken state" >&2
  exit 1
fi

if ! "$PY_BIN" scripts/verify.py splits >/dev/null 2>&1; then
  echo "!! split verification FAILED -- the frozen data and the code disagree;" >&2
  echo "   refusing to archive a state whose ground truth is ambiguous." >&2
  exit 1
fi

echo "==> archiving data/ and runs/ -> $ARCHIVE"
tar -czf "$ARCHIVE" \
  --exclude='__pycache__' \
  $( [ -d data ] && echo data ) \
  $( [ -d runs ] && echo runs ) \
  2>/dev/null || true

if [ ! -s "$ARCHIVE" ]; then
  echo "!! archive is empty -- nothing was captured; aborting" >&2
  rm -f "$ARCHIVE"
  exit 1
fi

echo "==> recording checksum"
shasum -a 256 "$ARCHIVE" | tee "${ARCHIVE}.sha256"

echo "==> tagging code"
if git rev-parse "$TAG" >/dev/null 2>&1; then
  echo "   tag $TAG already exists; archive written but tag left untouched"
else
  git tag -a "$TAG" -m "$MSG"
  echo "   tagged $TAG"
fi

echo
echo "Snapshot complete."
echo "  archive : $ARCHIVE"
echo "  restore : tar -xzf '$ARCHIVE' -C '$REPO_DIR'"
echo "  code    : git checkout $TAG"
echo
echo "Confirm the Drive sync has finished before deleting anything."
