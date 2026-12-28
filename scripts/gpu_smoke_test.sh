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
#   scripts/gpu_smoke_test.sh splat stereo     # only some: splat mask trellis tripo triposplat stereo 4d cad cadrille
#                                              #   textcad game rig exhibit archive svg song songedit
#                                              #   audio tts subtitles stems sfx style voices
#                                              #   improve image video film motion more3d
#   scripts/gpu_smoke_test.sh world omnisvg    # only when named, because of their large extra downloads: world (a described
#                                              #   360° place, 32 GB), omnisvg (17 GB), bestsong (XL song models, 27 GB),
#                                              #   pixalmv (Pixal3D from several views, 22 GB), animate4d (ActionMeshV2:
#                                              #   video → animated 3D model, 12 GB), animate4dgs (the same as animated
#                                              #   Gaussian splats, 8 GB more, and gsplat is compiled)
#   HF_TOKEN=hf_xxx scripts/gpu_smoke_test.sh  # token for TRELLIS.2's gated DINOv3 (or save it in Settings)
#
# Needs: uv (or the app's bundled openlift-uv), git, ffmpeg. First run downloads ~120 GB of
# environments and weights if you test everything (2.7 adds about 110 GB: image 18, video 28, motion 18, more3d 30, …);
# budget a few hours on a fast connection.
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
if [ -n "${CONDA_PREFIX:-}" ] || [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "note: a conda/virtual environment is active (${CONDA_DEFAULT_ENV:-${VIRTUAL_ENV:-}}); OpenLift ignores it" \
    "(its compilers, CUDA and Python) for installs and jobs." | tee -a "$LOG"
fi

ol() { "$UV" run --quiet --project "$ROOT/worker" --frozen --python 3.12 python -m openlift_worker \
         --data-dir "$DATA" --adapters-dir "$ROOT/adapters" --uv "$UV" "$@"; }
# Shows a job while it runs: its progress on one line that is rewritten, everything else as it comes.
show() {
  if [ -t 1 ]; then
    awk -v w="$(tput cols 2>/dev/null || echo 100)" '/^\[ *[0-9.]+%\]/ {printf "\r\033[K%s", substr($0, 1, w - 1); fflush(); on = 1; next}
      /is already installed with its models/ {next}
      {if (on) print ""; on = 0; print substr($0, 1, 400); fflush()} END {if (on) print ""}'
  else grep --line-buffered -v "is already installed with its models" || true; fi
}
asked() { local s; for s in "${SELECTED[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }   # named on the command line
want() { [ ${#SELECTED[@]} -eq 0 ] && return 0; local s; for s in "${SELECTED[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

ensure() {  # ensure <backend> [optional model …]: install env + default weights (+ these) if not there yet; fails if any fails
  local state out rc
  if [ $# -gt 1 ]; then
    ensure "$1" || return 1
    out="$(mktemp)"
    ol install "$1" --models-only --models "${@:2}" 2>&1 | tee -a "$LOG" "$out" | show
    rc=${PIPESTATUS[0]}
    if [ $rc -eq 0 ] || grep -q "is already installed with its models" "$out"; then rm -f "$out"; return 0; fi
    WHY="$(sed -nE 's/^\[ *[0-9.]+%\] failed +//p' "$out" | tail -n1 | cut -c1-200)"
    rm -f "$out"; return 1
  fi
  WHY=""; GATED=""
  state="$(ol backends 2>/dev/null | awk -v b="$1" '$1 == b {print $2}')"
  out="$(mktemp)"
  if [ "$state" = "installed" ] || [ "$state" = "ready" ]; then
    ol install "$1" --models-only 2>&1 | tee -a "$LOG" "$out" | show   # fetch any missing default weights
    rc=${PIPESTATUS[0]}
    if [ $rc -eq 0 ] || grep -q "is already installed with its models" "$out"; then rm -f "$out"; return 0; fi
  else
    if [ "$state" = "outdated" ]; then
      echo "== updating $1 (its install recipe changed in this version; reuses downloads from the cache)"
    else
      echo "== installing $1 (first time only)"
    fi
    ol install "$1" 2>&1 | tee -a "$LOG" "$out" | { grep --line-buffered -E "^\[|error" || true; }
    rc=${PIPESTATUS[0]}
    state="$(ol backends 2>/dev/null | awk -v b="$1" '$1 == b {print $2}')"
    if [ $rc -eq 0 ] && { [ "$state" = "installed" ] || [ "$state" = "ready" ]; }; then rm -f "$out"; return 0; fi
  fi
  # why it failed, for the summary: the first compiler/pip error, else the job's last message
  WHY="$(sed -n '/^First errors:/,/^Last output:/p' "$out" | grep -m1 -iE 'error[: ]|fatal' | grep -v '^First errors:' | cut -c1-200)"
  [ -n "$WHY" ] || WHY="$(sed -nE 's/^\[ *[0-9.]+%\] failed +//p' "$out" | tail -n1 | cut -c1-200)"
  if grep -qiE "is gated|gated repo|401 Client Error" "$out"; then
    GATED="$(grep -m1 -oE 'https://huggingface.co/[A-Za-z0-9._/-]+' "$out")"
    WHY="$WHY (gated model: accept its licence${GATED:+ at $GATED}, then save a read token in Settings → Hugging Face token or set HF_TOKEN)"
  fi
  rm -f "$out"
  return 1
}
install_failed() { RESULTS+=("FAIL  install $1: ${WHY:-see $LOG}"); }

run() {  # run <label> <pipeline> [-i k=v ...] [-p k=v ...]; sets LAST_OUT to the job's log tail
  local label="$1"; shift
  local t0=$SECONDS out rc
  echo "== $label"
  local tmp; tmp="$(mktemp)"
  ol run "$@" 2>&1 | tee -a "$LOG" "$tmp" | show; rc=${PIPESTATUS[0]}
  out="$(cat "$tmp")"; rm -f "$tmp"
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
SPLAT=""
if want splat; then
  ensure sfm && ensure gsplat && ensure cad && ensure blender || install_failed "sfm/gsplat/cad/blender"
  run "photos → splat + mesh + CAD + Godot asset + FBX" photos_to_splat -i media="$PHOTOS" \
    -p quality=preview -p extract_mesh=true -p export_cad=true -p target_size_mm=2000 \
    -p game_ready=true -p game_engine=godot -p real_size_m=20 -p fbx=true && MESH="$(artifact mesh 'outputs/mesh.glb')" \
    && SPLAT="$(artifact splat 'outputs/scene.ply')"
fi

if want mask; then
  # background removal with the AI model (ONNX Runtime, CPU), then masked camera solving and training
  if ensure segment && ensure sfm && ensure gsplat; then
    run "photos → splat with AI background removal" photos_to_splat -i media="$PHOTOS" -p quality=preview -p background=ai \
      && [ -z "$SPLAT" ] && SPLAT="$(artifact splat 'outputs/scene.ply')"   # splat finishing can use this one
  else install_failed segment; fi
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

if want textcad; then
  # Text → CAD: llama.cpp is compiled for this GPU on first install (about 5–15 min), then the language
  # model writes a CadQuery program that the CAD tools build and check.
  if ensure llm && ensure cad; then
    run "text → CAD part (Gemma 4 12B, drawn, looked at and corrected)" text_to_cad \
      -p "prompt=A mounting plate 120 x 80 x 6 mm with a 2 mm chamfer on its four vertical corner edges, four 6.5 mm through holes 10 mm in from each corner, and a 40 mm through hole in the middle." \
      -p model=gemma4-12b -p attempts=4
    run "text → CAD part from a rough idea, prompt improved first" text_to_cad \
      -p "prompt=a wall bracket for a 40 mm pipe, two screws" -p model=gemma4-12b -p enhance=true -p attempts=4
  else install_failed llm; fi
fi

if want game; then
  if [ -n "$MESH" ]; then
    ensure cad && ensure blender && run "mesh → Unreal asset + FBX" game_ready -i mesh="$MESH" -p game_engine=unreal -p fbx=true -p real_size_m=1.5
  else RESULTS+=("SKIP  mesh → game asset (no mesh to use)"); fi
fi

if want exhibit || want archive; then
  if [ -z "$MESH" ] && ensure cad; then
    MESH="$WORK/test_mesh.glb"
    [ -f "$MESH" ] || "$STORAGE/envs/cad/bin/python" -c "import numpy as np, trimesh; m=trimesh.creation.icosphere(4, radius=0.5); m.visual.vertex_colors=(np.c_[m.vertices*0.9+0.5, np.ones(len(m.vertices))]*255).clip(0,255).astype('uint8'); m.export('$MESH')" 2>>"$LOG" || MESH=""
  fi
fi

if want exhibit; then
  if ensure cad; then
    run "scan optimiser (web: decimate, bake, Draco + WebP, LODs)" scan_optimise -i mesh="$MESH" -p preset=web \
      && OPT="$(artifact mesh '_web\.glb$')"
    if [ -n "$SPLAT" ]; then
      run "splat finishing (floaters, crop, SPZ)" splat_finish -i splat="$SPLAT" -p crop=auto
    else RESULTS+=("SKIP  splat finishing (no splat: run the splat or mask case too)"); fi
    run "exhibit packager (kiosk + WebXR, 3 languages)" exhibit_package -i model="${OPT:-$MESH}" -p prepare=false \
      -p "title_en=Smoke test object" -p "title_hi=परीक्षण वस्तु" -p "title_kn=ಪರೀಕ್ಷಾ ವಸ್ತು" -p languages=en+hi+kn
  else install_failed cad; fi
fi

if want archive; then
  ensure cad && run "archival package (BagIt + report)" archive -i files="$MESH" -p "title=Smoke test object" \
    -p identifier=SMOKE-0001 -p "institution=OpenLift smoke test"
fi

if want svg; then
  if ensure vector; then
    run "image → SVG (VTracer)" image_to_svg -i image="$IMG" -p preset=illustration
  else install_failed vector; fi
  if ensure llm; then
    run "text → SVG (Gemma 4 12B)" text_to_svg \
      -p "prompt=A museum direction sign, 3:1, dark green, white arrow pointing left and the words 'Space Gallery'" \
      -p model=gemma4-12b -p attempts=3
  else install_failed llm; fi
fi
if asked omnisvg; then
  if ensure diffusion omnisvg-8b omnisvg-base; then
    run "text → SVG (OmniSVG 8B, 4 versions)" text_to_svg -p model=omnisvg -p "prompt=A green leaf icon with a light vein in the middle" -p versions=4
    run "image → SVG redrawn (OmniSVG 8B)" image_to_svg -i image="$IMG" -p method=redraw -p versions=2
  else install_failed "diffusion (OmniSVG)"; fi
fi

if want song || want songedit || asked improve || asked bestsong; then
  # ACE-Step 1.5: about 10 GB of weights on first install; songs take seconds to a minute on a 16 GB card
  if ensure acestep; then
    run "text → song (ACE-Step 1.5: Hindi + English lyrics, 30 s, 2 versions)" text_to_song -p mode=lyrics \
      -p "prompt=gentle folk lullaby, soft female vocals, acoustic guitar, tabla" \
      -p $'lyrics=[Verse]\nतारों की छाँव में सो जा\nचंदा मामा गाए लोरी\n[Chorus]\nSleep now, little one\nThe stars will keep you warm' \
      -p language=hi -p duration=30 -p variants=2 && SONG="$(artifact audio '\.wav$')"
    run "text → song from a description (the planner writes the lyrics)" text_to_song -p mode=describe \
      -p "prompt=An upbeat English song for children about the planets of the solar system" -p duration=45 -p variants=1
    run "text → instrumental (exhibit loop, fades)" text_to_song -p mode=instrumental \
      -p "prompt=calm ambient soundscape for a science museum gallery, soft synth pads, piano" -p duration=60 \
      -p variants=1 -p fade_in=2 -p fade_out=4 -p format=mp3
    if want improve || want song; then
      if ensure llm; then
        run "text → song from a rough idea, words and style written by Gemma 4 first" text_to_song -p mode=describe -p enhance=true \
          -p "prompt=ek geet hamare vigyan sangrahalaya ke liye, khush mizaaj" -p language=hi -p duration=60 -p variants=2
      else install_failed llm; fi
    fi
    if asked bestsong; then
      if ensure acestep acestep-xl-sft acestep-lm-4b && ensure llm; then
        run "text → song with the best models (XL SFT, 4B planner) and an improved prompt" text_to_song -p mode=describe -p enhance=true \
          -p model=xl-sft -p "prompt=a warm Hindi song about the first steam engine of Mysore" -p language=hi -p duration=90 -p variants=1
      else install_failed "acestep (XL)"; fi
    fi
    if want songedit; then
      if [ -n "$SONG" ]; then
        run "song editing: extend by 15 s" song_edit -i song="$SONG" -p edit=extend -p extend_seconds=15 -p variants=1
        run "song editing: restyle (cover)" song_edit -i song="$SONG" -p edit=cover \
          -p "prompt=jazz piano trio, brushed drums, warm female vocals" -p strength=0.7 -p variants=1
        run "song editing: redo 10–20 s" song_edit -i song="$SONG" -p edit=repaint -p start=10 -p end=20 -p variants=1
      else RESULTS+=("SKIP  song editing (the first song failed)"); fi
    fi
  else install_failed acestep; fi
fi

# ---------------------------------------------------------------- 2.2 audio suite
AUD="$WORK/audio"; mkdir -p "$AUD"
if want audio || want tts || want subtitles || want stems || want sfx || want style || want voices; then
  # test media made by ffmpeg: 20 s of "music" with timed lyrics, a 10 s silent clip, a 22 s silent clip
  [ -s "$AUD/music.wav" ] || ffmpeg -loglevel error -y -f lavfi -i "sine=frequency=220:duration=20" -f lavfi \
    -i "sine=frequency=330:duration=20" -f lavfi -i "sine=frequency=60:duration=20" \
    -filter_complex "[0][1][2]amix=inputs=3,volume=2,aformat=channel_layouts=stereo" "$AUD/music.wav"
  printf '[ti:Smoke test]\n[00:01.00]Welcome to the museum of science\n[00:06.00]विज्ञान संग्रहालय में स्वागत\n[00:11.00]ವಿಜ್ಞಾನ ವಸ್ತುಸಂಗ್ರಹಾಲಯಕ್ಕೆ ಸ್ವಾಗತ\n[00:16.00]Thank you for visiting\n' > "$AUD/music.lrc"
  [ -s "$AUD/clip.mp4" ] || ffmpeg -loglevel error -y -f lavfi -i "testsrc2=size=1280x720:rate=25" -t 10 \
    -c:v libx264 -pix_fmt yuv420p "$AUD/clip.mp4"
  [ -s "$AUD/long.mp4" ] || ffmpeg -loglevel error -y -f lavfi -i "testsrc2=size=1280x720:rate=25" -t 22 \
    -c:v libx264 -pix_fmt yuv420p "$AUD/long.mp4"
fi
VOICE=""
if want tts || want subtitles || want audio || want voices; then
  if ensure kokoro; then
    run "narration (Kokoro, English, CPU)" text_to_speech -p engine=kokoro -p language=en -p accent=american \
      -p $'prompt=Welcome to the Visvesvaraya Industrial and Technological Museum. This steam engine was built in 1923.\n\nIt pulled trains between Bangalore and Mysore for forty years.' \
      && VOICE="$(artifact audio '\.wav$')"
    run "narration (Kokoro, Hindi, male)" text_to_speech -p engine=kokoro -p language=hi -p voice=male \
      -p "prompt=विश्वेश्वरय्या औद्योगिक एवं प्रौद्योगिकी संग्रहालय में आपका स्वागत है।" -p format=mp3
  else install_failed kokoro; fi
  if want tts; then
    # Indic Parler-TTS is gated: accept AI4Bharat's terms on huggingface.co and save a token in Settings (or HF_TOKEN)
    if ensure parler; then
      run "narration (Indic Parler-TTS, Kannada, GPU)" text_to_speech -p engine=parler -p language=kn -p voice=female \
        -p "prompt=ವಿಶ್ವೇಶ್ವರಯ್ಯ ಕೈಗಾರಿಕಾ ಮತ್ತು ತಾಂತ್ರಿಕ ವಸ್ತುಸಂಗ್ರಹಾಲಯಕ್ಕೆ ಸುಸ್ವಾಗತ. ಈ ಉಗಿ ಎಂಜಿನ್ ೧೯೨೩ರಲ್ಲಿ ನಿರ್ಮಿಸಲಾಯಿತು."
      run "narration (Indic Parler-TTS, Indian English and Hindi voices)" text_to_speech -p engine=parler -p language=en \
        -p voice=male -p tone=calm -p "prompt=This engine pulled trains between Bangalore and Mysore for forty years."
    elif [ -n "$GATED" ]; then
      RESULTS+=("SKIP  Indic narration (Parler-TTS): its model is gated. Accept AI4Bharat's terms at $GATED, save a read token in Settings → Hugging Face token (or export HF_TOKEN=...), then rerun: $0 tts")
    else install_failed parler; fi
  fi
fi
if want audio; then
  if ensure audiotools; then
    run "kiosk-ready audio (−16 LUFS, MP3) incl. a video's sound" audio_finish -i audio="$AUD/music.wav" \
      -i audio="$AUD/clip.mp4" ${VOICE:+-i audio="$VOICE"} -p preset=kiosk -p format=mp3
    run "seamless gallery loop" audio_finish -i audio="$AUD/music.wav" -p preset=gallery -p loop=true -p format=ogg
    if [ -n "$VOICE" ]; then
      run "narration + music mix onto a video (ducking)" audio_mix -i voice="$VOICE" -i music="$AUD/music.wav" \
        -i video="$AUD/clip.mp4" -p voice_start=1
    fi
    run "lyric video (1080p, English / Hindi / Kannada lines)" lyric_video -i song="$AUD/music.wav" -p subtitle=VITM
  else install_failed audiotools; fi
fi
if want subtitles; then
  if ensure whisper && ensure audiotools; then
    if [ -n "$VOICE" ]; then
      ffmpeg -loglevel error -y -i "$AUD/clip.mp4" -i "$VOICE" -map 0:v -map 1:a -c:v copy -c:a aac -shortest "$AUD/talk.mp4"
      run "subtitles (Whisper turbo) + captions burned into the video" transcribe -i media="$AUD/talk.mp4" \
        -p language=auto -p burn_in=true
      run "subtitles translated to English (Whisper large-v3)" transcribe -i media="$VOICE" -p task=translate
    else RESULTS+=("SKIP  subtitles (no narration to transcribe: the Kokoro case failed)"); fi
  else install_failed whisper; fi
fi
if want voices; then
  # My voices: clone the Kokoro narration (standing in for a person's recording), speak in it, change a video's voice
  if [ -z "$VOICE" ]; then
    RESULTS+=("SKIP  voices (no narration to clone: the Kokoro case failed)")
  elif ensure whisper; then
    VID=""
    run "clone a voice (consent: own voice) from the English narration" clone_voice -i recording="$VOICE" \
      -p "name=Smoke test voice" -p consent=self -p language=en \
      && VID="$(basename "$(dirname "$(artifact file 'voice\.json$')")")"
    if [ -n "$VID" ]; then
      if ensure chatterbox; then
        run "narration in the cloned voice (Chatterbox V3, English)" text_to_speech -p engine=clone -p voice_id="$VID" \
          -p language=en -p "prompt=This engine pulled trains between Bangalore and Mysore for forty years."
        run "narration in the cloned voice (Chatterbox V3, Hindi, lively)" text_to_speech -p engine=clone \
          -p voice_id="$VID" -p language=hi -p tone=lively -p "prompt=यह भाप इंजन उन्नीस सौ तेईस में बना था।"
        if ensure demucs; then
          [ -s "$AUD/talk.mp4" ] || ffmpeg -loglevel error -y -i "$AUD/clip.mp4" -i "$VOICE" -map 0:v -map 1:a -c:v copy \
            -c:a aac -shortest "$AUD/talk.mp4"
          run "voice changer on a video, background kept (Demucs + Chatterbox)" voice_changer -i song="$AUD/talk.mp4" \
            -p voice_id="$VID"
        else install_failed demucs; fi
      else install_failed chatterbox; fi
      # IndicF5 is gated: accept AI4Bharat's conditions on huggingface.co (a token is already saved for Parler)
      if ensure indicf5; then
        run "narration in the cloned voice (IndicF5, Kannada)" text_to_speech -p engine=clone -p clone_engine=indicf5 \
          -p voice_id="$VID" -p language=kn -p "prompt=ಈ ಉಗಿ ಎಂಜಿನ್ ೧೯೨೩ರಲ್ಲಿ ನಿರ್ಮಿಸಲಾಯಿತು."
      elif [ -n "$GATED" ]; then
        RESULTS+=("SKIP  cloned voice in Kannada (IndicF5): its model is gated. Accept AI4Bharat's conditions at $GATED, then rerun: $0 voices")
      else install_failed indicf5; fi
    fi
  else install_failed whisper; fi
fi
if want stems; then
  if ensure demucs; then
    run "stems (HTDemucs: vocals, drums, bass, other + instrumental)" stems -i song="${SONG:-$AUD/music.wav}"
  else install_failed demucs; fi
fi
if want sfx; then
  if ensure mmaudio; then
    run "sound effect from text (MMAudio, 2 versions)" sound_effects -p "prompt=heavy rain on a tin roof, distant thunder" \
      -p duration=8 -p variants=2
    run "soundtrack for a silent 10 s clip" sound_effects -i video="$AUD/clip.mp4" -p "prompt=whirring machines" -p variants=1
    run "soundtrack for a 22 s clip (scored in pieces)" sound_effects -i video="$AUD/long.mp4" -p variants=1
  else install_failed mmaudio; fi
fi
if want style; then
  if ensure acestep; then
    STYLE_SONGS=()
    for f in "$STORAGE"/jobs/*text_to_song*/songs/*.wav; do [ -f "$f" ] && STYLE_SONGS+=(-i "songs=$f"); done
    if [ ${#STYLE_SONGS[@]} -ge 4 ]; then
      run "house style (ACE-Step LoKr, 100 epochs) + a test song" learn_style "${STYLE_SONGS[@]:0:12}" \
        -p "name=Smoke style" -p adapter=lokr -p epochs=100 -p test_song=true
    else RESULTS+=("SKIP  house style (needs at least 2 songs: run the song case first)"); fi
  else install_failed acestep; fi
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

# ---------------------------------------------------------------- 2.7: pictures, video, films, motion, more 3D
PIC="$WORK/castle.jpg"
[ -s "$PIC" ] || ffmpeg -loglevel error -y -i "$(ls "$PHOTOS"/*.JPG | head -n1)" -vf "scale=1600:-2" "$PIC" 2>>"$LOG"
if want improve; then
  if ensure llm; then
    run "prompt improved for a picture (Gemma 4)" improve_prompt -p enhance_kind=image -p "prompt=our dinosaur gallery at night, for a poster"
  else install_failed llm; fi
fi
if want image; then
  if ensure diffusion birefnet-general big-lama realesrgan-x4plus grounding-dino sam2; then
    run "text → image (FLUX.2 klein, 2 versions)" text_to_image -p "prompt=a brass astrolabe on dark velvet, soft side light" -p model=klein -p variants=2
    MADE="$(artifact image 'pictures/.*\.png$')"
    run "picture changed by instruction" edit_image -i image="$PIC" -p "prompt=make it a snowy winter morning" -p model=klein -p variants=1
    run "something taken out of a photo by its name (DINO + SAM + LaMa)" fill_image -i image="$PIC" -p action=remove -p "pick=a window"
    run "something new put into a part named by words" fill_image -i image="$PIC" -p action=change -p "pick=the sky" -p "prompt=make the sky a warm sunset" -p variants=1
    run "picture extended to 21:9" fill_image -i image="$PIC" -p action=extend -p extend_to=21:9 -p variants=1
    run "cut out on white (BiRefNet)" cutout_image -i images="${MADE:-$PIC}" -p background=white -p square=true -p shadow=true
    run "picture enlarged 2× (Real-ESRGAN)" upscale_image -i images="$PIC" -p factor=2
  else install_failed diffusion; fi
fi
VIDEO=""
if want video || want film; then
  if ensure diffusion fastwan22-5b realesr-general; then
    if want video; then
      run "text → video (FastWan 2.2, 5 s, 480p)" text_to_video -p "prompt=a steam locomotive leaves a small station, white steam, morning light" \
        -p seconds=5 -p size=480p -p model=fast && VIDEO="$(artifact video '\.mp4$')"
      run "picture → video, 8 s in two parts, 720p" text_to_video -i image="$PIC" -p "prompt=clouds drift slowly over the castle, leaves move" -p seconds=8 -p size=720p -p model=fast
      if ensure diffusion seedvr2-3b; then
        run "video sharpened 1.5–2× (SeedVR2)" upscale_video -i videos="${VIDEO:-$CLIP}"
      else install_failed "diffusion (SeedVR2)"; fi
    fi
    if want film; then
      if ensure llm && ensure kokoro && ensure audiotools; then
        run "story → film: storyboard, two shots, English narration" story_film -p "prompt=How a steam engine pumped water out of a mine" -p make=film -p seconds=10 \
          -p size=480p -p engine=kokoro -p accent=american -p language=en -p music=false -p burn_subtitles=true
      else install_failed "llm/kokoro/audiotools"; fi
    fi
  else install_failed "diffusion (video)"; fi
fi
if want motion; then
  MOVE=""
  # Kimodo reads text with Meta Llama 3 8B, which is gated: accept Meta's terms on huggingface.co first
  if ensure kimodo; then
    run "text → body motion (Kimodo)" text_to_motion -p "prompt=A person walks forward, stops, and waves with the right hand." -p seconds=5 -p variants=1 \
      && MOVE="$(artifact motion '\.bvh$')"
  elif [ -n "$GATED" ]; then
    RESULTS+=("SKIP  text → motion (Kimodo): its text reader Meta Llama 3 8B is gated. Accept Meta's terms at $GATED, then rerun: $0 motion")
  else install_failed kimodo; fi
  if [ -n "$MOVE" ]; then
    if ensure blender; then run "motion → mannequin (GLB with the clip)" animate_character -i motion="$MOVE"; else install_failed blender; fi
  fi
  ensure pose || install_failed pose
fi
if want more3d; then
  if ensure pixal3d; then run "image → 3D true to the picture (Pixal3D, 1024)" image_to_mesh_pixal -i image="$IMG" -p resolution=1024; else install_failed pixal3d; fi
  if ensure hunyuan3d; then run "image → clean shape (Hunyuan3D 2.1)" image_to_mesh_hunyuan -i image="$IMG" -p octree=384; else install_failed hunyuan3d; fi
  if ensure partcrafter; then run "image → model in 5 parts (PartCrafter)" image_to_parts -i image="$IMG" -p parts=5; else install_failed partcrafter; fi
  if ensure diffusion moge2 big-lama; then
    run "photo → scene with depth (MoGe-2)" picture_to_scene -i image="$PIC"
    if ensure trellis2; then
      run "text → 3D model (FLUX.2 klein + TRELLIS.2)" text_to_3d -p "prompt=a hand-painted wooden toy elephant on wheels" -p maker=trellis2
    else install_failed trellis2; fi
  else install_failed "diffusion (MoGe-2)"; fi
fi
if asked pixalmv; then   # 22 GB more: Pixal3D's multi-view weights, with the four views Pixal3D itself ships as an example
  V="$DATA/src/Pixal3D/assets/mv_images/example"
  if ensure pixal3d pixal3d-mv && [ -f "$V/view00_azim000.png" ]; then
    run "4 views → 3D (Pixal3D multi-view)" image_to_mesh_pixal -i image="$V/view00_azim000.png" -i image="$V/view01_azim090.png" \
      -i image="$V/view02_azim180.png" -i image="$V/view03_azim270.png" -p resolution=1024
    run "2 views, front and back (Pixal3D)" image_to_mesh_pixal -i image="$V/view00_azim000.png" -i image="$V/view02_azim180.png" -p view_angles=back
  else install_failed "pixal3d (multi-view)"; fi
fi
A="$DATA/src/ActionMeshV2/assets"   # ActionMeshV2's own examples: frames already cut out, a GLB and a Y-up splat
if asked animate4d; then   # 12 GB: ActionMeshV2's motion model and mesh weights, DINOv2 (TripoSG is shared with the tripo case)
  if ensure actionmesh && [ -d "$A/alien" ]; then
    run "video → animated model, made from the first frame (ActionMeshV2)" video_to_animated_3d -i video="$A/alien" -p seconds=0
    run "video + your model → animated model (ActionMeshV2)" video_to_animated_3d -i video="$A/kangaroo" -i asset="$A/kangaroo.glb" \
      -p seconds=0 -p glb_format=morph
    # the kangaroo in front of a busy photo, to be followed by name
    K="$WORK/kangaroo_at_the_castle.mp4"
    [ -s "$K" ] || ffmpeg -loglevel error -y -loop 1 -i "$PIC" -framerate 24 -i "$A/kangaroo/%02d.webp" -filter_complex \
      "[0]scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720[bg];[1]scale=-2:560[k];[bg][k]overlay=(W-w)/2:H-h-60:shortest=1,format=yuv420p" \
      -c:v libx264 -r 24 "$K" 2>>"$LOG"
    if ensure diffusion grounding-dino sam2; then
      run "a subject cut out of a video by name (SAM 2.1)" cutout_video -i video="$K" -p pick=kangaroo -p seconds=0
      run "busy video + your model → animated model, followed by name" video_to_animated_3d -i video="$K" -i asset="$A/kangaroo.glb" \
        -p pick=kangaroo -p seconds=0
    else install_failed "diffusion (SAM 2.1)"; fi
    if ensure diffusion flux2-klein-4b fastwan22-5b; then
      run "text → animated model (FLUX.2 klein + FastWan + ActionMeshV2)" text_to_animated_3d \
        -p "prompt=a small brown dog sits, then stands up and wags its tail" -p seconds=4 -p size=480p
    else install_failed "diffusion (video)"; fi
  else install_failed actionmesh; fi
fi
if asked animate4dgs; then   # 8 GB more: the Gaussian weights and TripoSplat's files; gsplat is compiled on install
  if ensure actionmesh actionmesh-gaussians triposplat-animate && [ -d "$A/robot_dance" ]; then
    run "video → animated Gaussian splat (ActionMeshV2)" video_to_animated_3d -i video="$A/robot_dance" -p representation=gaussians -p seconds=0
    run "video + your splat → animated splat (ActionMeshV2)" video_to_animated_3d -i video="$A/camel" -i asset="$A/camel.ply" \
      -p representation=gaussians -p splat_up=+Y -p seconds=0
  else install_failed "actionmesh (Gaussian splats)"; fi
fi
if asked world; then
  if ensure diffusion qwen-image-base qwen-image-2512 qwen-image-lightning qwen-360 moge2 big-lama realesrgan-x4plus; then
    run "described place → 360° picture → 3D place" picture_to_scene -p view=360 \
      -p "prompt=inside a 1920s steam engine hall, tall arched windows, brass and green paint, morning light"
  else install_failed "diffusion (360°)"; fi
fi

echo; echo "================ summary"; printf '%s\n' "${RESULTS[@]}" | tee -a "$LOG"
printf '%s\n' "${RESULTS[@]}" | grep -q '^FAIL' && exit 1 || exit 0
