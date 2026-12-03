#!/usr/bin/env bash
# OpenLift Studio — GPU smoke test for an NVIDIA workstation (Linux).
#
# Installs every tool that is not installed yet (same data folder and storage folder as the desktop
# app, so nothing is downloaded twice and everything lands where Settings → Storage says), then runs
# one small real job per pipeline and prints a pass/fail table. Test photos go to
# <storage>/smoke-test (or SMOKE_DIR). Jobs show up in the app's Jobs page afterwards.
# Close the app while this runs (one GPU queue).
#
#   scripts/gpu_smoke_test.sh                  # all pipelines
#   scripts/gpu_smoke_test.sh splat stereo     # only some: splat trellis tripo triposplat stereo 4d cad cadrille game rig
#   HF_TOKEN=hf_xxx scripts/gpu_smoke_test.sh  # token for TRELLIS.2's gated DINOv3 (or save it in Settings)
#
# Needs: uv (or the app's bundled openlift-uv), git, ffmpeg. First run downloads ~120 GB of
# environments and weights if you test everything; budget a few hours on a fast connection.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${OPENLIFT_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/openlift-studio}"
UV="${OPENLIFT_UV:-$(command -v openlift-uv || command -v uv || true)}"
# The storage folder chosen in Settings → Storage (tools, weights, caches, results go there).
STORAGE="$(python3 - "$DATA" <<'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
try:
    s = json.loads((d / "settings.json").read_text()).get("storage_dir") or ""
except Exception:
    s = ""
print(s or d)
PY
)"
WORK="${SMOKE_DIR:-$STORAGE/smoke-test}"
# keep the command-line worker's own small runtime off the system disk too
export UV_CACHE_DIR="${UV_CACHE_DIR:-$STORAGE/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$STORAGE/python}"
LOG="$WORK/smoke-$(date +%Y%m%d-%H%M%S).log"
SELECTED=("$@")
declare -a RESULTS=()

die() { echo "error: $*" >&2; exit 2; }
[ -n "$UV" ] || die "uv not found. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v git >/dev/null || die "git not found (sudo apt install git)"
command -v ffmpeg >/dev/null || die "ffmpeg not found (sudo apt install ffmpeg)"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: this test needs an NVIDIA GPU and driver"
[ -d "$STORAGE" ] || die "the storage folder $STORAGE is not available (drive not mounted?)"
if pgrep -f "openlift_worker.*serve" >/dev/null; then
  echo "warning: OpenLift Studio seems to be running; close it so both don't share the GPU." >&2
fi
mkdir -p "$WORK"
echo "data folder:    $DATA (settings, logs)"
echo "storage folder: $STORAGE (tools, weights, caches, results)"
echo "test data:      $WORK"; echo "log:            $LOG"
df -h "$STORAGE" | tail -n1 | awk '{print "free there:     " $4}'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOG"

ol() { "$UV" run --quiet --project "$ROOT/worker" --frozen --python 3.12 python -m openlift_worker \
         --data-dir "$DATA" --adapters-dir "$ROOT/adapters" --uv "$UV" "$@"; }
want() { [ ${#SELECTED[@]} -eq 0 ] && return 0; local s; for s in "${SELECTED[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

ensure() {  # ensure <backend>: install env + default weights if not installed yet
  local state
  state="$(ol backends 2>/dev/null | awk -v b="$1" '$1 == b {print $2}')"
  if [ "$state" = "installed" ] || [ "$state" = "ready" ]; then
    ol install "$1" --models-only >>"$LOG" 2>&1 || true   # fetch any missing default weights
    return 0
  fi
  if [ "$state" = "outdated" ]; then
    echo "== updating $1 (its install recipe changed in this version; reuses downloads from the cache)"
  else
    echo "== installing $1 (first time only)"
  fi
  local out; out="$(mktemp)"
  ol install "$1" 2>&1 | tee -a "$LOG" "$out" | grep --line-buffered -E "^\[|error" || true
  state="$(ol backends 2>/dev/null | awk -v b="$1" '$1 == b {print $2}')"
  if [ "$state" = "installed" ] || [ "$state" = "ready" ]; then rm -f "$out"; return 0; fi
  # why it failed, for the summary: the first compiler/pip error, else the job's last message
  WHY="$(sed -n '/^First errors:/,/^Last output:/p' "$out" | grep -m1 -iE 'error[: ]|fatal' | grep -v '^First errors:' | cut -c1-200)"
  [ -n "$WHY" ] || WHY="$(sed -nE 's/^\[ *[0-9.]+%\] failed +//p' "$out" | tail -n1 | cut -c1-200)"
  if grep -qiE "is gated|gated repo|401 Client Error" "$out"; then
    WHY="$WHY (gated model: accept its licence on huggingface.co, then set HF_TOKEN or save a token in Settings)"
  fi
  rm -f "$out"
  return 1
}
install_failed() { RESULTS+=("FAIL  install $1: ${WHY:-see $LOG}"); }

run() {  # run <label> <pipeline> [-i k=v ...] [-p k=v ...]; sets LAST_OUT to the job's log tail
  local label="$1"; shift
  local t0=$SECONDS out rc
  echo "== $label"
  out="$(ol run "$@" 2>&1 | tee -a "$LOG")"; rc=$?
  echo "$out" | tail -n 25
  LAST_OUT="$out"
  if [ $rc -eq 0 ]; then
    RESULTS+=("PASS  $label  ($((SECONDS - t0)) s)")
  else
    local why dir
    why="$(echo "$out" | sed -nE 's/^\[ *[0-9.]+%\] failed +//p' | tail -n1 | cut -c1-200)"
    RESULTS+=("FAIL  $label: ${why:-see $LOG}")
    dir="$(echo "$out" | sed -n 's/^job [^ ]* -> //p' | head -n1)"
    if [ -n "$dir" ] && [ -f "$dir/log.txt" ]; then
      { echo "---- last 40 lines of $dir/log.txt"; tail -n 40 "$dir/log.txt"; } >>"$LOG"
    fi
  fi
  return $rc
}
artifact() { echo "$LAST_OUT" | sed -n "s/^  -> $1: //p" | grep -E "${2:-.}" | head -n1; }

# ---------------------------------------------------------------- test data
PHOTOS="$WORK/ImageDataset_SceauxCastle/images"
if [ ! -d "$PHOTOS" ]; then
  git clone --depth 1 https://github.com/openMVG/ImageDataset_SceauxCastle.git "$WORK/ImageDataset_SceauxCastle" >>"$LOG" 2>&1 \
    || die "could not download the Sceaux castle photos"
fi
CLIP="$WORK/castle_orbit.mp4"
if [ ! -f "$CLIP" ]; then
  ffmpeg -loglevel error -y -framerate 3 -pattern_type glob -i "$PHOTOS/*.JPG" \
    -vf "scale=960:-2,format=yuv420p" -c:v libx264 -r 15 "$CLIP" || die "ffmpeg could not make the test clip"
fi

# ---------------------------------------------------------------- pipelines
MESH=""
if want splat; then
  ensure sfm && ensure gsplat && ensure cad && ensure blender || install_failed "sfm/gsplat/cad/blender"
  run "photos → splat + mesh + CAD + Godot asset + FBX" photos_to_splat -i media="$PHOTOS" \
    -p quality=preview -p extract_mesh=true -p export_cad=true -p target_size_mm=2000 \
    -p game_ready=true -p game_engine=godot -p real_size_m=20 -p fbx=true && MESH="$(artifact mesh 'outputs/mesh.glb')"
fi

# one object photo for the single-image tools (an example image from TripoSG's repository)
IMG="$WORK/object.png"
if [ ! -f "$IMG" ]; then
  curl -fsSL -o "$IMG" https://raw.githubusercontent.com/VAST-AI-Research/TripoSG/main/assets/example_data/hjswed.png \
    || cp "$(ls "$PHOTOS"/*.JPG | head -n1)" "$IMG"
fi

if want trellis; then
  if ensure trellis2; then
    run "image → textured mesh (TRELLIS.2, 512) + Unity asset" image_to_mesh -i image="$IMG" -p resolution=512 \
      -p export_cad=true -p game_ready=true -p game_engine=unity -p fbx=true && MESH="${MESH:-$(artifact mesh '\.glb$')}"
  else install_failed trellis2; fi
fi

if want tripo; then
  if ensure triposg; then
    run "image → detailed mesh (TripoSG)" image_to_mesh_tripo -i image="$IMG" -p steps=30 -p export_cad=true
  else install_failed triposg; fi
fi

if want triposplat; then
  if ensure triposplat; then
    run "image → splat (TripoSplat)" image_to_splat -i image="$IMG" -p num_gaussians=65536
  else install_failed triposplat; fi
fi

if want stereo; then
  if ensure iw3; then
    run "video → stereo full SBS (iw3)" stereo -i media="$CLIP" -p output_format=full_sbs
  else install_failed iw3; fi
fi

if want 4d; then
  if ensure sfm && ensure fourdgs; then
    run "video → 4D splat (4DGaussians, fast)" video_to_4d -i videos="$CLIP" -p quality=fast -p max_frames=40 -p export_frames=20
  else install_failed fourdgs; fi
fi

if { want cad || want game; } && [ -z "$MESH" ]; then
  # cad/game chosen on their own: use a small vertex-coloured test mesh
  if ensure cad; then
    MESH="$WORK/test_mesh.glb"
    [ -f "$MESH" ] || "$STORAGE/envs/cad/bin/python" -c "import numpy as np, trimesh; m=trimesh.creation.icosphere(4, radius=0.5); m.visual.vertex_colors=(np.c_[m.vertices*0.9+0.5, np.ones(len(m.vertices))]*255).clip(0,255).astype('uint8'); m.export('$MESH')" 2>>"$LOG" || MESH=""
  fi
fi

if want cad; then
  if [ -n "$MESH" ]; then
    ensure cad && run "mesh → CAD (coloured STEP)" mesh_to_cad -i mesh="$MESH" -p target_size_mm=300
  else RESULTS+=("SKIP  mesh → CAD (no mesh to use)"); fi
fi

if want cadrille; then
  if ensure cadrille && ensure cad; then
    BOX="$WORK/bracket.stl"
    [ -f "$BOX" ] || "$STORAGE/envs/cad/bin/python" -c "import trimesh; b=trimesh.creation.box((60,30,8)); h=trimesh.creation.cylinder(6,20); trimesh.boolean.difference([b,h], engine='manifold').export('$BOX')" 2>>"$LOG" \
      || "$STORAGE/envs/cad/bin/python" -c "import trimesh; trimesh.creation.box((60,30,8)).export('$BOX')"
    run "mesh → parametric CAD (cadrille)" parametric_cad -i source="$BOX" -p candidates=2
  else install_failed cadrille; fi
fi

if want game; then
  if [ -n "$MESH" ]; then
    ensure cad && ensure blender && run "mesh → Unreal asset + FBX" game_ready -i mesh="$MESH" -p game_engine=unreal -p fbx=true -p real_size_m=1.5
  else RESULTS+=("SKIP  mesh → game asset (no mesh to use)"); fi
fi

if want rig; then
  if ensure unirig && ensure cad; then
    # UniRig's example giraffe.glb is stored with Git LFS: a plain clone only has a small pointer file,
    # so fetch the real model from GitHub's LFS server and check it against the pointer's sha256.
    CHAR="$WORK/giraffe.glb"
    PTR="$(find "$STORAGE/src" -path '*UniRig/examples/giraffe.glb' 2>/dev/null | head -n1)"
    OID="$( [ -n "$PTR" ] && sed -n 's/^oid sha256://p' "$PTR")"
    if [ ! -s "$CHAR" ] || ! head -c 4 "$CHAR" | grep -q glTF; then
      REV="$(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print(next(s["rev"] for s in m["steps"] if s["type"]=="git"))' \
        "$ROOT/worker/openlift_worker/backends/unirig.json")"
      curl -fsSL --retry 3 -o "$CHAR" "https://media.githubusercontent.com/media/VAST-AI-Research/UniRig/$REV/examples/giraffe.glb" \
        2>>"$LOG" || rm -f "$CHAR"
    fi
    if [ -s "$CHAR" ] && [ -n "$OID" ] && [ "$(sha256sum "$CHAR" | cut -d' ' -f1)" != "$OID" ]; then rm -f "$CHAR"; fi
    if [ -s "$CHAR" ] && head -c 4 "$CHAR" | grep -q glTF; then
      run "auto-rig (UniRig) + Godot asset" auto_rig -i mesh="$CHAR" -p game_ready=true
    else RESULTS+=("FAIL  could not download UniRig's example giraffe.glb (see $LOG)"); fi
  else install_failed unirig; fi
fi

echo; echo "================ summary"; printf '%s\n' "${RESULTS[@]}" | tee -a "$LOG"
printf '%s\n' "${RESULTS[@]}" | grep -q '^FAIL' && exit 1 || exit 0
