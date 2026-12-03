#!/usr/bin/env bash
# Download the pinned uv release that OpenLift Studio bundles, verify its SHA-256 and place it
# where Tauri expects sidecar binaries: app/src-tauri/binaries/openlift-uv-<target-triple>[.exe]
# (named openlift-uv so the .deb never clashes with a system uv in /usr/bin)
#
#   scripts/fetch_uv.sh                       # for this machine
#   scripts/fetch_uv.sh x86_64-pc-windows-msvc
set -euo pipefail

UV_VERSION="0.11.32"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/app/src-tauri/binaries"
TRIPLE="${1:-$(rustc -vV 2>/dev/null | sed -n 's/^host: //p')}"
[ -n "$TRIPLE" ] || { echo "Pass a target triple, or install rustc." >&2; exit 1; }

case "$TRIPLE" in
  *windows*) ARCHIVE="uv-$TRIPLE.zip"; EXE=".exe" ;;
  *)         ARCHIVE="uv-$TRIPLE.tar.gz"; EXE="" ;;
esac
URL="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$ARCHIVE"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading $URL"
curl -fsSL -o "$TMP/$ARCHIVE" "$URL"
curl -fsSL -o "$TMP/$ARCHIVE.sha256" "$URL.sha256"
EXPECTED="$(cut -d' ' -f1 < "$TMP/$ARCHIVE.sha256")"
ACTUAL="$( (sha256sum "$TMP/$ARCHIVE" 2>/dev/null || shasum -a 256 "$TMP/$ARCHIVE") | cut -d' ' -f1)"
[ "$EXPECTED" = "$ACTUAL" ] || { echo "SHA-256 mismatch for $ARCHIVE" >&2; exit 1; }

mkdir -p "$TMP/x" "$OUT"
case "$ARCHIVE" in
  *.zip)
    if command -v unzip >/dev/null; then unzip -q "$TMP/$ARCHIVE" -d "$TMP/x"
    else python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$TMP/$ARCHIVE" "$TMP/x" \
      || python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$TMP/$ARCHIVE" "$TMP/x"; fi ;;
  *.tar.gz) tar -xzf "$TMP/$ARCHIVE" -C "$TMP/x" ;;
esac
BIN="$(find "$TMP/x" -type f -name "uv$EXE" | head -n1)"
[ -n "$BIN" ] || { echo "uv$EXE not found in $ARCHIVE" >&2; exit 1; }
install -m 0755 "$BIN" "$OUT/openlift-uv-$TRIPLE$EXE"
echo "uv $UV_VERSION -> $OUT/openlift-uv-$TRIPLE$EXE"
