#!/usr/bin/env bash
# Shallow-clone every upstream project at the exact commit pinned in the backend manifests, for
# the contract tests (worker/tests/test_contracts.py) and for reading the code OpenLift drives.
# Nothing here is needed to run the app: it clones what it needs itself when you install a tool.
#
#   scripts/fetch_upstream.sh [target-folder]       # default: .upstream/
#   OPENLIFT_UPSTREAM=.upstream uv run --project worker --extra test pytest worker/tests/test_contracts.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/.upstream}"
mkdir -p "$DEST"

clone() {  # clone <url> <commit> <folder>
  local url="$1" rev="$2" dir="$DEST/$3"
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$rev" ]; then
    echo "ok       $3 @ ${rev:0:10}"; return
  fi
  rm -rf "$dir"
  git init -q "$dir"
  git -C "$dir" remote add origin "$url"
  git -C "$dir" fetch -q --depth 1 origin "$rev"
  git -C "$dir" -c advice.detachedHead=false checkout -q FETCH_HEAD
  echo "cloned   $3 @ ${rev:0:10}"
}

# git steps of every manifest: url, rev, dest (first occurrence of each dest)
python3 - "$ROOT/worker/openlift_worker/backends" <<'EOF' > "$DEST/.pins"
import json, pathlib, sys
seen = set()
for f in sorted(pathlib.Path(sys.argv[1]).glob("*.json")):
    for st in json.loads(f.read_text()).get("steps", []):
        if st.get("type") == "git" and st.get("dest") not in seen:
            seen.add(st["dest"])
            print(st["url"], st["rev"], st["dest"])
EOF
while read -r url rev dir; do clone "$url" "$rev" "$dir"; done < "$DEST/.pins"

# LichtFeld Studio is external (users install it themselves); the adapter is tested against this commit.
clone https://github.com/MrNeRF/LichtFeld-Studio.git fce11b2ae4021d911e581d6942b553a0d3fe832a LichtFeld-Studio
# gsplat is installed from a wheel; its source at the same release, for reading.
clone https://github.com/nerfstudio-project/gsplat.git 937e29912570c372bed6747a5c9bf85fed877bae gsplat-1.5.3
echo "done: $DEST"
