# OpenLift Studio

Turn photos, video and single images into **Gaussian splats, 4D splats, textured meshes, stereo VR
video, CAD files and game-ready assets**, then take them to the gallery floor as **touch-screen and
Quest exhibits** and to the archive as **BagIt packages with a digitisation report**. Make the **sound**
for them too: songs with vocals in 50 languages, narration in English and 20 Indian languages,
subtitles, stems, sound effects, lyric videos and kiosk-ready audio. Everything runs on your own PC,
offline once set up.

OpenLift is one desktop app (Linux and Windows). It drives well-known open-source research projects
**unmodified, at pinned versions**, each in its own isolated Python environment. You pick the engines
you want on the Engines page; OpenLift checks that they fit your PC, installs them and downloads
their weights once. After that, nothing leaves your computer.

![Home: search, templates and every tool by workspace](docs/screenshots/home.png)

| Tool | What you give it | What you get | Runs on | GPU |
|---|---|---|---|---|
| Photos / video → Gaussian splat | overlapping photos or a walk-around video | `.ply` splat; optional mesh, STEP/STL/OBJ, Godot/Unity/Unreal asset, FBX/USDZ | COLMAP + [gsplat](https://github.com/nerfstudio-project/gsplat) (or your [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio)) | 6 GB+, 12 GB comfortable |
| Video → 4D Gaussian splat | one or more videos of a moving scene | playable 4D splat sequence | [4DGaussians](https://github.com/hustvl/4DGaussians) | 10 GB+ (Linux) |
| Image → textured 3D mesh | one photo or drawing | PBR-textured `.glb`, optional CAD/game export | [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | 12 GB+ (Linux) |
| Image → detailed mesh (Tripo) | one image | high-detail mesh, optional TRELLIS.2 texturing | [TripoSG](https://github.com/VAST-AI-Research/TripoSG) | 8 GB+ (Linux) |
| Image → Gaussian splat (Tripo) | one image | `.ply` / `.splat` | [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) | 10 GB+ |
| 2D → stereo 3D | video or photos | full/half SBS, VR180, anaglyph | [iw3 (nunif)](https://github.com/nagadomi/nunif) | 4 GB+ |
| Mesh → CAD files | any mesh | STEP with colours, STL, OBJ at real size | OpenCascade (CadQuery/OCP) | — |
| Parametric CAD | a mesh or an image | editable CadQuery `.py`, STEP, STL | [cadrille](https://github.com/col14m/cadrille) | 6 GB+ |
| Mesh → game-ready asset | any mesh | LODs, convex collision, baked textures, engine naming for Godot/Unity/Unreal, FBX/USDZ | xatlas, CoACD, Blender (bpy) | — |
| Auto-rig a character (Tripo) | a character mesh | skinned skeleton (GLB/FBX) | [UniRig](https://github.com/VAST-AI-Research/UniRig) | 8 GB+ (Linux) |
| Text → CAD part | a description with dimensions | editable CadQuery `.py`, STEP, STL (checked, repaired) | Qwen2.5-Coder on [llama.cpp](https://github.com/ggml-org/llama.cpp) + OpenCascade | 6 GB (7B) / 12 GB (14B), or CPU |
| Scan optimiser | a heavy scan or photogrammetry mesh | light GLB + 2 LODs: baked colour and normal map, optional Draco/WebP | trimesh, xatlas, DracoPy | — |
| Splat finishing | a Gaussian splat | cleaned `.ply` and compressed `.spz` (floaters, crop, table removed) | numpy/SciPy, SPZ | — |
| Exhibit packager | a model or splat (+ narration) | one offline HTML exhibit + `openlift-exhibit/1` folder: hotspots, 3 languages, WebXR | three.js, [Spark](https://github.com/sparkjsdev/spark) | — |
| Archival package | any results | BagIt bag: glTF + PLY, Dublin Core, paradata, SHA-256, report | — | — |
| Text → SVG | a description | plain editable SVG for CorelDRAW / Inkscape | Qwen2.5-Coder (llama.cpp) | 6 GB, or CPU |
| Image → SVG | pictures | editable vector shapes (SVG) | [VTracer](https://github.com/visioncortex/vtracer) | — |
| Text → Song | a description, or your lyrics and a style | songs with vocals or instrumentals (WAV/FLAC/MP3), timed lyrics (`.lrc`) | [ACE-Step 1.5](https://github.com/ACE-Step/ACE-Step-1.5) | 6 GB+, 12 GB comfortable (Linux) |
| Song editing | a song | a restyled version (cover), a section redone, or the song extended | ACE-Step 1.5 | as above |
| Songs → House style | 8–20 songs that share a style | a style add-on (LoKr / LoRA) Text → Song can use | ACE-Step 1.5 (its own trainer) | 16 GB (Linux) |
| Text → Narration | a script | narration (WAV/FLAC/MP3…) with SRT, WebVTT and LRC captions | [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) (English, Hindi + 7), [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) (21 languages) | Kokoro: CPU; Parler: 4 GB, or CPU (slow) |
| Speech → Subtitles | audio or video | SRT, WebVTT, LRC (word timing), transcript; English translation; captions burned in | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3 / turbo) | 4 GB, or CPU |
| Song → Stems | songs or videos | vocals, drums, bass, other (or 6 parts) and an instrumental | [Demucs v4](https://github.com/adefossez/demucs) | 4 GB, or CPU |
| Text / Video → Sound effects | a description, or a silent video | sound effects and ambiences, or the video with a matching soundtrack | [MMAudio](https://github.com/hkchengrex/MMAudio) | 8 GB (Linux) |
| Kiosk-ready audio | audio files and videos | one loudness (EBU R128), safe true peaks, trimmed, faded or seamless loops; videos keep their picture | FFmpeg, pyloudnorm | — |
| Narration + music mix | a narration, a music bed, a video | a mix where the music dips under the voice; the video's new soundtrack | FFmpeg | — |
| Song → Lyric video | a song with timed lyrics | an MP4 with the lyrics filling in word by word, visualiser, Indian scripts | FFmpeg, Pillow (HarfBuzz) | — |

Photos → splat can **remove the background** of turntable and photo-tent captures (a plain backdrop with
OpenCV, or any background with the ISNet model on the CPU), so only the object is solved and trained.
**Batch digitisation** watches a folder with one subfolder per object and makes each one's result,
archival package and report.

Everything also has a viewer: splats (with the input photos' viewpoints), 4D playback, meshes with
LOD / collision / skeleton toggles, point clouds, stereo video, images, generated code, and songs (a
waveform, lyrics that follow the music, and how each song was made). It opens
files from anywhere, not only OpenLift's results: `.glb .gltf .obj`(+`.mtl` and textures) `.stl .ply
.fbx .dae .3mf .vrm`, Draco/meshopt/KTX2-compressed glTF, splats (`.ply .splat .spz .ksplat .sog`),
CAD (`.step .iges .brep`, with colours) and `.usdz .usd .blend .abc` (the last two groups are
converted once in the CAD and Blender tools' environments, so those tools must be installed).

| | |
|---|---|
| ![CAD Studio: Text → CAD](docs/screenshots/workspace.png) | ![Engines: hardware check and compatibility](docs/screenshots/engines.png) |
| ![Viewer: hotspots in three languages](docs/screenshots/hotspots.png) | ![Packaged exhibit: touch screen, three languages](docs/screenshots/exhibit.png) |
| ![Splat viewer](docs/screenshots/viewer-splat.jpg) | ![Library](docs/screenshots/library.png) |
| ![Song: waveform and timed lyrics](docs/screenshots/song.png) | ![Audio: Text → Song](docs/screenshots/audio.png) |
| ![Text → Narration: Kannada, Hindi, English and 18 more Indian languages](docs/screenshots/narration.png) | ![Song → Lyric video: lines filling in word by word, Indian scripts](docs/screenshots/lyric-video.jpg) |

<sub>Screenshots from the test suite on a CPU-only machine: the splat is a 300-step preview of the
11-photo Sceaux castle set, not a full-quality GPU result.</sub>

## Requirements

- **Linux x86_64** (tested on Ubuntu/Kubuntu 24.04) or **Windows 10/11 x64**. TRELLIS.2, TripoSG,
  UniRig and 4DGaussians are Linux-only upstream; OpenLift installs ACE-Step (songs, house styles)
  and MMAudio (sound effects) on Linux only for now.
- **NVIDIA GPU** with a recent driver (550+). 12–16 GB VRAM runs every tool; TRELLIS.2 uses its
  low-VRAM mode and 512/1024 resolutions there. CAD, game export, the exhibit and archive tools,
  background masking, SVG tracing, Kokoro narration and the audio tools (loudness, mixing, lyric
  videos, captions) work without a GPU; Whisper, Demucs and Indic Parler-TTS run on the CPU too, slower. The Engines page sorts your PC into a
  hardware tier and says, for each engine, whether it fits, will be slow, or needs more VRAM or RAM.
- Disk: about 1 GB for the app and its runtime, plus what you install (shown on each tool's card;
  everything together is roughly 180 GB; ACE-Step's optional XL model adds 18.8 GB).
- For tools that compile CUDA code once at install time (TRELLIS.2, TripoSG, 4DGaussians): a C++
  compiler (`sudo apt install build-essential`) and the **CUDA 12.4 toolkit or a newer 12.x**.
  Ubuntu's own `nvidia-cuda-toolkit` package is CUDA 12.0, which is too old for TRELLIS.2; OpenLift
  skips it and uses a newer one if present. To add CUDA 12.6 from NVIDIA's repository (it installs
  beside any older toolkit and does not touch the driver):

  ```bash
  wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt update && sudo apt install -y cuda-toolkit-12-6
  ```

  OpenLift finds `/usr/local/cuda-12.6` by itself (Settings → *CUDA toolkit* picks another one).
- Internet for installing tools and weights; none afterwards.

## Install

Download the latest release from the
[Releases page](https://github.com/asrivastava-curatorial-ws/openlift-studio/releases), or:

```bash
# Debian/Ubuntu
wget https://github.com/asrivastava-curatorial-ws/openlift-studio/releases/download/v2.1.0/OpenLift.Studio_2.1.0_amd64.deb
sudo apt install ./OpenLift.Studio_2.1.0_amd64.deb

# any Linux (AppImage)
wget https://github.com/asrivastava-curatorial-ws/openlift-studio/releases/download/v2.1.0/OpenLift.Studio_2.1.0_amd64.AppImage
chmod +x OpenLift.Studio_2.1.0_amd64.AppImage && ./OpenLift.Studio_2.1.0_amd64.AppImage
```

On Windows run `OpenLift.Studio_2.1.0_x64-setup.exe` (per-user install, no admin rights).
To remove the Debian package later: `sudo apt remove open-lift-studio` (your data folder stays).

On first start OpenLift prepares its private worker runtime (Python 3.12 and a few packages, about
60 MB, once). Then open **Engines** and install the tools you need. Only TRELLIS.2 needs a Hugging
Face account: accept the [DINOv3 licence](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
and paste a free read token in **Settings**.

### Where things are stored

The big things — tool environments, their Python runtimes, model weights, download caches and job
results (roughly 120 GB if you install every tool) — live in the **storage folder**. By default that
is `~/.local/share/openlift-studio` (Linux) or `%LOCALAPPDATA%\openlift-studio` (Windows), i.e. on
your system drive.

To keep them on another drive, open **Settings → Storage → Change…** and pick a folder there
(ideally before installing tools, so there is nothing to move). OpenLift then either

- **moves everything** — installed tools keep working and nothing is downloaded again. Paths inside
  the tool environments are rewritten and every tool is re-checked in its new place; on the same
  drive this takes seconds, otherwise it copies (keeping links, so the size stays the same). If
  anything fails before the switch, the old folder stays exactly as it was; or
- **starts fresh** there (optionally deleting the old tools and weights to free the space).

Pointing it at an existing OpenLift storage folder (after reinstalling your system, or when the
drive is mounted somewhere else) reuses everything in it. Settings, logs and the app's own small
runtime always stay in the default folder, so OpenLift still starts — and tells you — when the
storage drive is unplugged. With the command-line setup described below, the same is:

```bash
openlift storage                                   # where things are and how much space they use
openlift storage --move-to /mnt/data/openlift      # move everything there
```

(`OPENLIFT_DATA_DIR` still moves the whole data folder, settings included, for special setups.)

## Use

1. **Home** — search ("3D from a photo", "STEP", "exhibit", "SVG", "song"), start from a template, or pick
   any tool. **Ctrl+K** finds tools, pages, jobs and results from anywhere. Drop files on the window
   to use them in the open tool.
2. **Workspaces** — 3D Studio, Capture & Reconstruct, Video, CAD Studio, Characters, Exhibits &
   Archive, Graphics and Audio. Each shows one tool at a time:
   - inputs on the left, the current run in the middle, settings on the right (advanced ones folded
     away), and the tool's history below;
   - each tool says whether it fits this PC and what to install first.
3. **Library** — every result and added file, with thumbnails, favourites, tags, notes, and "How it
   was made" (engines, weights, hardware, time). **Send to…** passes a result to the next tool.
4. **Viewer** — orbit, pan, zoom, up axis, photo viewpoints of a splat, 4D playback, LODs, collision
   hulls, skeletons and screenshots. **Measure**, **set the real scale** and **Hotspots** (title, text
   and narration in English, Hindi and Kannada, plus a camera view) are saved with the file; **Package
   as exhibit…** goes straight to the packager. **Open file…** shows files made with other software
   too.
5. **Batch digitisation** — choose a watched folder, the capture tool and the archive metadata. Each
   object's subfolder is processed once it stops changing, and its archival package and report land in
   the results folder.
6. **Engines** — this PC's hardware and tier, and every engine's fit, licence and tested hardware. You
   install engines and their weights here. The link button next to a weight file sets where it
   downloads from (another Hugging Face repository, revision or mirror), or takes files you downloaded
   yourself (**Use files from a folder…**).

**Songs:** Text → Song makes two versions at a time from a description (a local model writes the
lyrics) or from your lyrics and a style. Each song is saved with its timed lyrics (`.lrc`) and a
`.json` of how it was made (style, lyrics, tempo, key, seed), so you can make it again or change it
with Song editing: restyle it, redo a section with new words, or make it longer. Vocals in 50
languages, among them English, Hindi, Tamil, Telugu, Bengali, Punjabi and Sanskrit. Kannada,
Malayalam, Marathi and Gujarati are not on ACE-Step's list: choose *Automatic* and listen. ACE-Step's
makers allow commercial use of the music; check a song does not closely imitate an existing one
before publishing it.

**Narration, subtitles and kiosk sound (2.2):** Text → Narration reads a label or script aloud —
Kokoro on any CPU (English, Hindi and seven more), Indic Parler-TTS on the GPU for English and 20
Indian languages including Kannada, Tamil, Telugu and Malayalam, in named voices (Divya, Rohit, Anu,
Suresh…) — and writes captions with the timing of every sentence. The Exhibit packager can **speak its
own texts**: the description and every hotspot, in each language that has no recording. Speech →
Subtitles makes SRT and WebVTT subtitles, a transcript and word-timed lyrics with Whisper, translates
into English, and can burn the captions into a copy of the video. Song → Stems separates vocals,
drums, bass and the rest; Song → Lyric video turns a song and its `.lrc` into a sing-along video.
Kiosk-ready audio levels a whole gallery to one loudness (−16 LUFS for kiosks, EBU R128 −23 for
projection) with safe peaks and seamless loops; the Narration + music mix ducks the music under a
voice. Sound effects come from MMAudio — from a description, or matching a silent clip — and
Songs → House style teaches Text → Song the sound of your own songs. The Viewer plays narration with
its captions and shows subtitles that sit beside a video.

**My voices: voice cloning (2.3).**
- **Voice → Clone a voice** makes a voice from 10–60 seconds of one person speaking. It keeps the
  clearest 6–15 seconds with an exact transcript, and the speaker's consent: their own voice, or
  their named agreement. OpenLift does not clone a voice without it.
- **Text → Narration → My voice (cloned)** reads any script in that voice. Chatterbox Multilingual V3
  (Resemble AI, MIT) speaks 23 languages, including English and Hindi. IndicF5 (AI4Bharat, MIT
  weights) speaks 11 Indian languages, among them Kannada, Tamil, Telugu, Malayalam, Marathi and
  Bengali.
- **Speech → Another voice** re-speaks a recording or a video's speech in one of your voices. The
  words and timing stay, and Demucs keeps the music and sounds underneath.

Everything made in a cloned voice carries Resemble AI's inaudible PerTh watermark and a
`.voice.json` saying whose voice it is and on what consent. Like Indic Parler-TTS, IndicF5 is
gated: accept AI4Bharat's conditions on Hugging Face once. Its vocoder, Vocos (MIT), downloads with it.

**From a scan to the gallery floor:**
1. Photos → splat (with *Remove a plain backdrop* for turntable captures), or a mesh from elsewhere.
2. Scan optimiser or Splat finishing.
3. Viewer: Measure → set scale, add hotspots.
4. Exhibit packager.
5. Archival package.

The packaged exhibit is one HTML file that opens offline in any browser and in kiosk mode
(`chrome --kiosk --app=file:///…/exhibit.html`). Its folder version runs on tablets over the museum
network (`python3 serve.py`) and, with `adb reverse tcp:8000 tcp:8000`, in the Quest browser with
WebXR at real size. See the README.txt inside the folder.

Tips for captures: walk around the subject with 60–80 % overlap between photos, keep exposure fixed,
avoid motion blur. A 30–60 s video works too; OpenLift picks the sharpest frames. Photos carry no
absolute scale, so measure one real dimension and enter it as the real size for CAD or games.

### Browser mode and command line

The worker also runs without the desktop shell — handy on a headless GPU box:

```bash
git clone https://github.com/asrivastava-curatorial-ws/openlift-studio.git && cd openlift-studio
npm --prefix ui ci && npm --prefix ui run build
uv run --project worker --frozen python -m openlift_worker serve --ui-dir ui/dist --open
```

and every tool works from the terminal (jobs also appear in the app):

```bash
alias openlift='uv run --project worker --frozen python -m openlift_worker --adapters-dir adapters'
openlift backends                                 # what is installed
openlift install gsplat                           # environment + weights
openlift pipelines                                # tools and their parameters
openlift run photos_to_splat -i media=$HOME/photos/statue -p quality=standard -p extract_mesh=true
openlift run stereo -i media=$HOME/videos/clip.mp4 -p output_format=vr180
openlift storage --move-to /mnt/data/openlift     # keep tools and weights on another drive
```

## Build from source

```bash
sudo apt install build-essential curl wget file libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev \
  libsoup-3.0-dev libayatana-appindicator3-dev patchelf          # Ubuntu 22.04/24.04
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh     # Rust
# Node.js 20+ and uv (curl -LsSf https://astral.sh/uv/install.sh | sh) are also needed

git clone https://github.com/asrivastava-curatorial-ws/openlift-studio.git && cd openlift-studio
scripts/fetch_uv.sh                      # bundled uv, checksum-verified
npm --prefix ui ci && npm --prefix app ci
npm --prefix app run build -- --bundles deb,appimage   # → app/src-tauri/target/release/bundle/
```

`npm --prefix app run dev` starts the app with hot-reloading UI.

## How it works

```
 Tauri shell (Rust)  ── starts ──▶  worker (Python, FastAPI on 127.0.0.1, random port + token)
   └ web UI (Preact, three.js, Spark)  ◀── REST + server-sent events ──┘
                                         └ jobs run adapters in per-tool environments:
                                            envs/gsplat, envs/trellis2, envs/iw3, …  (uv, pinned)
```

- **Upstream code is never edited.** Each tool's manifest (`worker/openlift_worker/backends/*.json`)
  pins the exact commit or wheel, and small adapters (`adapters/*.py`) call the projects' own
  functions and scripts, then report progress over a JSON-lines protocol. Updating a tool means
  changing a pin and re-running the contract tests.
- **Isolation.** Every tool gets its own virtual environment with the PyTorch and CUDA build its
  project was tested with (PyTorch 2.4 to 2.10, CUDA 12.x), so conflicting requirements never meet.
  CUDA extensions are compiled once at install time.
- **Offline.** Weights are fetched with `huggingface_hub` into one shared cache; jobs run with
  `HF_HUB_OFFLINE=1`.
- **Security.** The worker listens on 127.0.0.1 only and requires a per-session token; the UI's
  content security policy only allows that local origin; your Hugging Face token is stored with
  user-only permissions and never shown again.

## Testing

Results of the release tests are in [docs/TEST_REPORT.md](docs/TEST_REPORT.md).

```bash
cd worker
uv run --frozen --extra test pytest -q --ignore=tests/test_integration.py tests      # unit, API, envs, downloads
../scripts/fetch_upstream.sh ../.upstream
OPENLIFT_UPSTREAM=../.upstream uv run --frozen --extra test pytest -q tests/test_contracts.py
```

- **Contract tests** check that every upstream function, flag and file the adapters rely on exists
  at the pinned commit.
- **Integration tests** (`tests/test_integration.py`, opt-in) run real pipelines end-to-end on CPU:
  COLMAP on real photos, splat training with gsplat's reference rasterizer, mesh extraction,
  coloured STEP, Unity package with baked textures, FBX/USDZ via Blender, and iw3 stereo video.
- **UI tests** (`tests/ui/ui_smoke.py`) drive the real UI in Chrome: every page, every viewer mode
  (WebGL output is checked), settings round-trip, and a CAD job started from the UI.
  `tests/ui/viewer_formats.py` opens CAD, USD/Blender, FBX, Collada, 3MF, OBJ+MTL and glTF files made
  elsewhere and exercises the Engines page's source dialog.
  - `tests/ui/exhibit_ui.py` covers the scan optimiser, Viewer measuring/scale/hotspots, packaging from
    the Viewer, archiving from the Library, Image → SVG and batch digitisation.
  - `tests/ui/exhibit_viewer.py` drives a packaged exhibit (one file and folder): pins, cards,
    languages, narration and the idle reset.
  - `tests/ui/bake_render.py` checks the baked normal-map convention and the GLB writer (PNG, JPEG,
    WebP, Draco) in three.js.
  - `tests/ui/audio_ui.py` covers the Audio workspace: the song view (waveform, timed lyrics),
    Song editing, Text → Narration's languages, narration captions and video subtitles in the Viewer.
- **Audio tests** run the audio tools for real (loudness checked with ffmpeg's EBU R128 meter, the
  music dip under a voice measured, lyric videos and captions rendered) and the GPU engines against
  scripted stand-ins (`tests/fake_audio`). With `OPENLIFT_TEST_KOKORO_PY` and
  `OPENLIFT_TEST_KOKORO_MODELS` (a Kokoro environment and its model folder), or `OPENLIFT_TEST_DEMUCS_PY`
  (a Python with Demucs 4.1), they also run real Kokoro narration and real Demucs separation.
- **Storage tests** (`tests/test_storage.py`, `tests/ui/storage_ui.py`) move real uv environments,
  weights, caches and results to another folder (by copy and by rename) and back, check rollback,
  cancel, an unplugged drive, starting fresh and reusing a storage folder at a new mount point,
  then run jobs from the moved tools.
- **GPU smoke test** — on an NVIDIA machine, `scripts/gpu_smoke_test.sh` installs every tool and runs
  one small real job per pipeline (TRELLIS.2, TripoSG, TripoSplat, 4DGaussians, cadrille, UniRig…),
  then prints a pass/fail table.

## Troubleshooting

- **Blank window on Linux with NVIDIA** — OpenLift sets `WEBKIT_DISABLE_DMABUF_RENDERER=1` for
  NVIDIA drivers automatically; on other GPUs try starting it with that variable set.
- **A tool fails to install** — the error shows the first compiler errors; the full output is in
  Jobs → Log. Compiling CUDA code needs `gcc`/`g++` (`sudo apt install build-essential`) and CUDA
  12.4+ (see Requirements); Settings → *Parallel compile jobs* = 1 helps on low RAM.
- **"Gated" download error** — accept the model's licence on Hugging Face with the account whose
  token is in Settings.
- **Turntable capture: COLMAP places few photos** — choose *Background → Remove a plain backdrop* (or
  the AI method for busy backgrounds), keep the camera still and light even, and use a backdrop and
  turntable in one plain colour. Mask previews appear in the job's results.
- **WebXR button missing on the Quest** — WebXR needs https:// or localhost: use the folder version
  with `serve.py` and `adb reverse tcp:8000 tcp:8000`, or put the folder on an HTTPS server.
- **A weight download fails (repository moved, site blocked)** — Engines → the link button next to it:
  enter another repository or a mirror server, or download the files yourself (browser, `git lfs`,
  `hf download <repo> --local-dir <folder>`) and choose **Use files from a folder…**. The tools still
  find them under the original name.
- **Out of GPU memory** — use the 512 resolution (TRELLIS.2), fewer Gaussians (TripoSplat), the
  *preview* quality, or close other GPU apps (ComfyUI, games).
- **"The storage folder … is not available"** — the drive holding your tools and weights is not
  mounted. Connect it and press Retry, or choose another folder in Settings → Storage.
- **A tool shows "incomplete" after moving storage** — it did not pass its check in the new place
  (rare; e.g. a compiled extension that remembers its folder). Press Reinstall on its card.
- Logs: `~/.local/share/openlift-studio/logs/` and each job's `log.txt`.

## Licence

OpenLift Studio is free software: **GPL-3.0-or-later** (see [LICENSE](LICENSE)).

The research projects and weights it installs keep their own licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and on each tool's card. Several are
**non-commercial** (4DGaussians' rasterizer, nvdiffrast in TRELLIS.2, cadrille weights, BRIA RMBG
background removal): fine for museum and research use, but check before commercial work. The 2.0
additions are all permissive: llama.cpp (MIT) with Qwen2.5-Coder (Apache-2.0), ONNX Runtime (MIT)
with ISNet (Apache-2.0), VTracer (MIT/Apache-2.0), DracoPy (Apache-2.0), and the exhibit viewer's
three.js and Spark (MIT) and Noto fonts (OFL). 2.1's ACE-Step 1.5 is MIT (code and weights), with
Qwen3-Embedding-0.6B (Apache-2.0) as its text encoder. In 2.2, Kokoro (Apache-2.0), Indic Parler-TTS
(Apache-2.0), faster-whisper and Whisper (MIT) and the audio tools are free and open; **MMAudio's
weights are non-commercial** (CC BY-NC 4.0, with Apple's research-licensed CLIP), and **Demucs'
weights have no clear licence** (the code is MIT): the Engines page labels both.
