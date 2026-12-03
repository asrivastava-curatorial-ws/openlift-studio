# OpenLift Studio

Turn photos, video and single images into **Gaussian splats, 4D splats, textured meshes, stereo VR
video, CAD files and game-ready assets** — on your own NVIDIA GPU, offline once set up.

OpenLift is one desktop app (Linux and Windows) that drives well-known open-source research projects
**unmodified, at pinned versions**, each in its own isolated Python environment. You pick the tools
you want in the Models page; OpenLift installs them and downloads their weights once. After that,
nothing leaves your computer.

![Jobs page: a photos → splat job with mesh, CAD and game export](docs/screenshots/jobs.png)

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

Everything also has a viewer: splats (with the input photos' viewpoints), 4D playback, meshes with
LOD / collision / skeleton toggles, point clouds, stereo video, images and generated code. It opens
files from anywhere, not only OpenLift's results: `.glb .gltf .obj`(+`.mtl` and textures) `.stl .ply
.fbx .dae .3mf .vrm`, Draco/meshopt/KTX2-compressed glTF, splats (`.ply .splat .spz .ksplat .sog`),
CAD (`.step .iges .brep`, with colours) and `.usdz .usd .blend .abc` (the last two groups are
converted once in the CAD and Blender tools' environments, so those tools must be installed).

| | |
|---|---|
| ![Splat viewer](docs/screenshots/viewer-splat.jpg) | ![Models page](docs/screenshots/models.png) |
| ![Game asset with collision hulls](docs/screenshots/viewer-game-hulls.png) | ![Create page](docs/screenshots/create.png) |

<sub>Screenshots from the test suite on a CPU-only machine: the splat is a 300-step preview of the
11-photo Sceaux castle set, not a full-quality GPU result.</sub>

## Requirements

- **Linux x86_64** (tested on Ubuntu/Kubuntu 24.04) or **Windows 10/11 x64**. TRELLIS.2, TripoSG,
  UniRig and 4DGaussians are Linux-only upstream.
- **NVIDIA GPU** with a recent driver (550+). 12–16 GB VRAM runs every tool; TRELLIS.2 uses its
  low-VRAM mode and 512/1024 resolutions there. CAD and game export work without a GPU.
- Disk: about 1 GB for the app and its runtime, plus what you install (shown on each tool's card;
  everything together is roughly 120 GB).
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
wget https://github.com/asrivastava-curatorial-ws/openlift-studio/releases/download/v1.2.0/OpenLift.Studio_1.2.0_amd64.deb
sudo apt install ./OpenLift.Studio_1.2.0_amd64.deb

# any Linux (AppImage)
wget https://github.com/asrivastava-curatorial-ws/openlift-studio/releases/download/v1.2.0/OpenLift.Studio_1.2.0_amd64.AppImage
chmod +x OpenLift.Studio_1.2.0_amd64.AppImage && ./OpenLift.Studio_1.2.0_amd64.AppImage
```

On Windows run `OpenLift.Studio_1.2.0_x64-setup.exe` (per-user install, no admin rights).
To remove the Debian package later: `sudo apt remove open-lift-studio` (your data folder stays).

On first start OpenLift prepares its private worker runtime (Python 3.12 and a few packages, about
60 MB, once). Then open **Models** and install the tools you need. Only TRELLIS.2 needs a Hugging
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

1. **Create** — pick a tool, add your files, adjust the few settings that matter (advanced ones are
   folded away), press **Start job**. A tool that isn't installed yet tells you so.
2. **Jobs** — live progress per step, metrics, warnings and the full log. Results can be viewed,
   shown in the file manager, or sent on to another tool ("Use in… CAD files / Game-ready asset /
   Auto-rig / Parametric CAD").
3. **Viewer** — orbit, pan, zoom; switch the up-axis, step through the input photos' viewpoints of a
   splat, play 4D sequences, show LODs, collision hulls and skeletons, save screenshots. **Open file…**
   shows files made with other software too.
4. **Models** — install tools and download their weights. The link button next to a weight file sets
   where it downloads from (another Hugging Face repository, revision or mirror server, e.g. when a
   repository has moved), or takes files you downloaded yourself (**Use files from a folder…**).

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
- **Isolation.** Every tool gets its own virtual environment (PyTorch 2.6 + CUDA 12.4 wheels), so
  conflicting requirements never meet. CUDA extensions are compiled once at install time.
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
  elsewhere and exercises the Models page's source dialog.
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
- **A weight download fails (repository moved, site blocked)** — Models → the link button next to it:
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
background removal): fine for museum and research use, but check before commercial work.
