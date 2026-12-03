OpenLift Studio turns photos, video and single images into **Gaussian splats, 4D splats, textured
meshes, stereo VR video, CAD files and game-ready assets** on your own NVIDIA GPU, offline once set
up. It drives open-source research projects unmodified, at pinned versions, each in its own Python
environment, and downloads their weights once.

## Downloads

| File | For |
|---|---|
| `OpenLift.Studio_1.2.0_amd64.deb` | Debian, Ubuntu, Kubuntu: `sudo apt install ./OpenLift.Studio_1.2.0_amd64.deb` |
| `OpenLift.Studio-1.2.0-1.x86_64.rpm` | Fedora, openSUSE |
| `OpenLift.Studio_1.2.0_amd64.AppImage` | any x86_64 Linux: `chmod +x` it and run it |
| `OpenLift.Studio_1.2.0_x64-setup.exe`, `.msi` | Windows 10/11, built by CI; the GPU tools are best supported on Linux |

## Requirements

- An NVIDIA GPU with driver 550 or newer; 12–16 GB of VRAM runs every tool.
- Tools that compile CUDA code at install time (TRELLIS.2, TripoSG, 4DGaussians) need
  `build-essential` and the CUDA 12.4 toolkit or a newer 12.x. Ubuntu's own `nvidia-cuda-toolkit`
  (CUDA 12.0) is too old; the README shows how to add CUDA 12.6 beside it.
- TRELLIS.2 needs a free Hugging Face token with access to Meta's DINOv3 encoder.

## Tested on an RTX A4000 16 GB (Kubuntu 24.04, driver 580)

Passed: photos → splat + mesh + CAD + Godot + FBX/USDZ (PSNR 31.6 dB), image → detailed mesh
(TripoSG), image → splat (TripoSplat), video → stereo SBS (iw3), mesh → coloured STEP, parametric
CAD (cadrille), mesh → Unreal asset, and the TRELLIS.2 install (built with CUDA 12.6).

Fixed after that run, GPU re-test pending: TRELLIS.2 generation (missing `einops`, 1.1.4),
video → 4D splat and auto-rigging with UniRig (1.1.3).

## Changes

- **1.2.0:** the viewer opens files made anywhere: STEP (with colours), IGES and BREP; USD/USDZ,
  .blend and Alembic; FBX, Collada, 3MF and VRM; OBJ with its materials and textures; glTF with
  separate files or Draco/meshopt/KTX2 compression. Each weight file can download from another
  repository, revision or mirror (Models → link button), or use files you downloaded yourself.
- **1.1.5:** model downloads from the desktop app work (they failed with "No module named
  'openlift_worker'"; downloads made by the GPU smoke test were not affected).
- **1.1.4:** recipes can add small packages to installed tools without a rebuild ("top-ups");
  TRELLIS.2 gets `einops` for its background remover this way.
- **1.1.3:** a CUDA toolkit older than a tool needs is skipped (Ubuntu's 12.0 broke CuMesh); the
  broken pip-only CUDA fallback is removed; 4DGaussians' point file is written with plain numbers;
  UniRig gets its missing config file and its weights load offline by repo id (fixed in place for
  earlier downloads); install and job errors show the real compiler or Python error.
- **1.1.2:** gsplat's environment gets setuptools (its CUDA kernels failed to load).
- **1.1.1:** dependency fixes for gsplat, 4DGaussians and TripoSG, checked in CI for Linux and Windows.
- **1.1.0:** choose where tools, weights and results are stored (Settings → Storage).

Full details: [CHANGELOG.md](CHANGELOG.md) and [docs/TEST_REPORT.md](docs/TEST_REPORT.md).

## Licences

OpenLift Studio is GPL-3.0. Every tool and model keeps its own licence, shown on its card in the app
and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Four tools include parts licensed for
non-commercial use only: cadrille (weights), 4DGaussians (Inria rasterizer), TRELLIS.2 (NVIDIA's
nvdiffrast for texture baking) and TripoSG (BRIA's RMBG-1.4 background remover, skipped for images
that already have a transparent background).
